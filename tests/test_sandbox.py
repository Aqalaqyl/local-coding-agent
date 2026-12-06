import tempfile
import unittest
from pathlib import Path

from local_coder.sandbox import (
    MAX_READ_BYTES,
    ProjectSandbox,
    ToolError,
    assert_safe_project,
    prepare_project,
)
from local_coder.tools import dispatch


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "proj"
        self.root.mkdir()
        self.sandbox = ProjectSandbox(self.root)

    def test_create_and_read_round_trip(self):
        created = dispatch(
            self.sandbox,
            "create_file",
            {"path": "src/app.py", "content": "print('héllo')\n"},
        )
        self.assertTrue(created["ok"], created)
        self.assertEqual((self.root / "src" / "app.py").read_text(encoding="utf-8"), "print('héllo')\n")
        read = dispatch(self.sandbox, "read_file", {"path": "src/app.py"})
        self.assertEqual(read["content"], "print('héllo')\n")
        listed = dispatch(self.sandbox, "list_files", {"path": "."})
        paths = [item["path"] for item in listed["entries"]]
        self.assertIn("src", paths)
        self.assertIn("src/app.py", paths)

    def test_create_refuses_existing_file(self):
        dispatch(self.sandbox, "create_file", {"path": "a.txt", "content": "one\n"})
        again = dispatch(self.sandbox, "create_file", {"path": "a.txt", "content": "two\n"})
        self.assertFalse(again["ok"])
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "one\n")

    def test_parent_traversal_does_not_escape(self):
        outside = Path(self.tmp.name) / "outside.txt"
        result = dispatch(
            self.sandbox,
            "create_file",
            {"path": "foo/../../outside.txt", "content": "nope\n"},
        )
        self.assertFalse(result["ok"], result)
        self.assertFalse(outside.exists())

    def test_absolute_path_inside_project(self):
        target = self.root / "inside.txt"
        result = dispatch(
            self.sandbox,
            "create_file",
            {"path": str(target), "content": "yes\n"},
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(target.read_text(encoding="utf-8"), "yes\n")

    def test_absolute_path_outside_project(self):
        outside = Path(self.tmp.name) / "nope.txt"
        result = dispatch(
            self.sandbox,
            "create_file",
            {"path": str(outside), "content": "nope\n"},
        )
        self.assertFalse(result["ok"])
        self.assertFalse(outside.exists())

    def test_symlink_directory_is_not_followed(self):
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (self.root / "linked").symlink_to(outside)
        result = dispatch(
            self.sandbox,
            "create_file",
            {"path": "linked/pwned.txt", "content": "nope\n"},
        )
        self.assertFalse(result["ok"], result)
        self.assertFalse((outside / "pwned.txt").exists())

    def test_symlink_file_is_not_read_or_replaced(self):
        outside = Path(self.tmp.name) / "secret.txt"
        outside.write_text("safe", encoding="utf-8")
        (self.root / "secret.txt").symlink_to(outside)
        read = dispatch(self.sandbox, "read_file", {"path": "secret.txt"})
        self.assertFalse(read["ok"])
        self.assertNotIn("safe", str(read))
        write = dispatch(
            self.sandbox,
            "create_file",
            {"path": "secret.txt", "content": "replaced\n"},
        )
        self.assertFalse(write["ok"])
        self.assertEqual(outside.read_text(encoding="utf-8"), "safe")

    def test_secrets_are_refused_and_examples_are_allowed(self):
        (self.root / ".env").write_text("TOKEN=1\n", encoding="utf-8")
        read = dispatch(self.sandbox, "read_file", {"path": ".env"})
        self.assertFalse(read["ok"])
        self.assertNotIn("TOKEN", str(read))
        blocked = dispatch(self.sandbox, "create_file", {"path": "keys/id_rsa", "content": "key"})
        self.assertFalse(blocked["ok"])
        self.assertFalse((self.root / "keys" / "id_rsa").exists())
        example = dispatch(
            self.sandbox,
            "create_file",
            {"path": ".env.example", "content": "TOKEN=\n"},
        )
        self.assertTrue(example["ok"], example)

    def test_list_skips_git_and_marks_symlinks(self):
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("x", encoding="utf-8")
        (self.root / "keep.txt").write_text("k", encoding="utf-8")
        (self.root / "link").symlink_to(self.root / "keep.txt")
        listed = dispatch(self.sandbox, "list_files", {})
        paths = {item["path"]: item["type"] for item in listed["entries"]}
        self.assertNotIn(".git", paths)
        self.assertNotIn(".git/config", paths)
        self.assertEqual(paths["keep.txt"], "file")
        self.assertEqual(paths["link"], "symlink")

    def test_binary_read_is_refused(self):
        (self.root / "bin.dat").write_bytes(b"abc\x00def")
        result = dispatch(self.sandbox, "read_file", {"path": "bin.dat"})
        self.assertFalse(result["ok"])
        self.assertNotIn("abc", result["error"])

    def test_large_read_is_truncated(self):
        payload = "a" * (MAX_READ_BYTES + 25)
        (self.root / "big.txt").write_text(payload, encoding="utf-8")
        result = dispatch(self.sandbox, "read_file", {"path": "big.txt"})
        self.assertTrue(result["ok"])
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["content"]), MAX_READ_BYTES)

    def test_null_byte_in_path(self):
        result = dispatch(self.sandbox, "read_file", {"path": "bad\x00name"})
        self.assertFalse(result["ok"])

    def test_system_directory_is_refused(self):
        with self.assertRaises(ToolError):
            assert_safe_project(Path("/etc"))
        with self.assertRaises(ToolError):
            ProjectSandbox(Path("/"))

    def test_prepare_project_creates_nested_directory(self):
        target = Path(self.tmp.name) / "new" / "app"
        created = prepare_project(target, create=True)
        self.assertTrue(created.is_dir())
        self.assertEqual(created, target.resolve())

    def test_prepare_project_refuses_symlink_into_system_dir(self):
        link = Path(self.tmp.name) / "etc-link"
        link.symlink_to("/etc")
        with self.assertRaises(ToolError):
            prepare_project(link / "agent-project", create=True)
        self.assertFalse(Path("/etc/agent-project").exists())

    def test_unknown_tool(self):
        result = dispatch(self.sandbox, "delete_file", {"path": "a.txt"})
        self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
