import json
import tempfile
import unittest
from pathlib import Path

from local_coder.loop import run_agent
from local_coder.sandbox import ProjectSandbox


class FakeClient:
    def __init__(self, replies):
        self.model = "fake"
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages, tools):
        self.seen.append(messages)
        if not self.replies:
            raise AssertionError("the agent asked for another model response")
        return self.replies.pop(0)


def tool_message(name, arguments, call_id="call_1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "proj"
        self.root.mkdir()
        self.sandbox = ProjectSandbox(self.root)

    def test_loop_creates_a_file_and_finishes(self):
        client = FakeClient(
            [
                tool_message("list_files", {"path": "."}, "call_list"),
                tool_message(
                    "create_file",
                    {"path": "hello.py", "content": "print('hello')\n"},
                    "call_create",
                ),
                tool_message("finish", {"summary": "Created hello.py."}, "call_finish"),
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Create hello.py", max_steps=5)
        self.assertTrue(result.completed)
        self.assertEqual(result.stop_reason, "finish")
        self.assertEqual(result.created_files, ["hello.py"])
        self.assertEqual((self.root / "hello.py").read_text(encoding="utf-8"), "print('hello')\n")
        self.assertEqual(result.steps, 3)
        tool_roles = [item["role"] for item in client.seen[1]]
        self.assertIn("tool", tool_roles)

    def test_failed_write_is_returned_and_a_later_write_can_succeed(self):
        outside = Path(self.tmp.name) / "evil.txt"
        client = FakeClient(
            [
                tool_message("create_file", {"path": "../evil.txt", "content": "nope\n"}, "call_bad"),
                tool_message("create_file", {"path": "ok.txt", "content": "yes\n"}, "call_ok"),
                tool_message("finish", {"summary": "Created ok.txt."}, "call_finish"),
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Write ok.txt", max_steps=5)
        self.assertTrue(result.completed)
        self.assertFalse(outside.exists())
        self.assertEqual((self.root / "ok.txt").read_text(encoding="utf-8"), "yes\n")
        second_request = json.dumps(client.seen[1])
        self.assertIn("outside the project", second_request)

    def test_text_reply_gets_one_nudge_then_can_finish(self):
        client = FakeClient(
            [
                {"role": "assistant", "content": "I will add the file."},
                tool_message("create_file", {"path": "a.txt", "content": "a\n"}),
                tool_message("finish", {"summary": "Created a.txt."}),
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Create a.txt", max_steps=5)
        self.assertTrue(result.completed)
        self.assertIn("not finished", json.dumps(client.seen[1]))
        self.assertTrue((self.root / "a.txt").is_file())

    def test_second_text_reply_stops_the_loop(self):
        client = FakeClient(
            [
                {"role": "assistant", "content": "thinking"},
                {"role": "assistant", "content": "Created nothing because the task was only a note."},
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Say hello", max_steps=5)
        self.assertTrue(result.completed)
        self.assertEqual(result.stop_reason, "message")
        self.assertEqual(result.steps, 2)

    def test_finish_without_summary_continues(self):
        client = FakeClient(
            [
                tool_message("finish", {}, "call_bad"),
                tool_message("finish", {"summary": "Nothing to add."}, "call_ok"),
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Look around", max_steps=4)
        self.assertTrue(result.completed)
        self.assertEqual(result.summary, "Nothing to add.")
        self.assertIn("summary is required", json.dumps(client.seen[1]))

    def test_finish_can_report_incomplete(self):
        client = FakeClient(
            [
                tool_message(
                    "finish",
                    {"summary": "The task needs a file edit.", "completed": False},
                )
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Edit README", max_steps=3)
        self.assertFalse(result.completed)
        self.assertEqual(result.stop_reason, "finish")

    def test_step_limit(self):
        client = FakeClient([tool_message("list_files", {"path": "."}) for _ in range(5)])
        result = run_agent(client=client, sandbox=self.sandbox, task="Loop", max_steps=2)
        self.assertFalse(result.completed)
        self.assertEqual(result.stop_reason, "max_steps")
        self.assertEqual(result.steps, 2)

    def test_invalid_tool_arguments_are_reported(self):
        client = FakeClient(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "create_file", "arguments": "not-json"},
                        }
                    ],
                },
                tool_message("finish", {"summary": "Could not write the file."}),
            ]
        )
        result = run_agent(client=client, sandbox=self.sandbox, task="Create a file", max_steps=3)
        self.assertTrue(result.completed)
        self.assertIn("JSON", json.dumps(client.seen[1]))
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
