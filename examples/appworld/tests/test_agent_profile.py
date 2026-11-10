"""The native profile must preserve the official examples and their pairing."""
import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_profile import TOOL_NAME, profile_path, render_profile, write_profile


class AgentProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "experiments/prompts/react_code_agent/instructions.txt"
        self.source.parent.mkdir(parents=True)
        self.source.write_text(
            "USER:\nAppWorld for {{ main_user.first_name }}: {{ app_descriptions }}\n"
            "ASSISTANT:\nInspect apps.\n```python\nprint(apis.api_docs.show_app_descriptions())\n```\n"
            "USER:\nOutput:\n```\nexample apps\n```\n"
            "ASSISTANT:\nFinish the example.\n```python\napis.supervisor.complete_task()\n```\n"
            "USER:\nOutput:\nExample complete.\n"
            "USER:\nInstructions apply to the actual task.\n"
            "USER:\nTask: {{ instruction }}\n"
        )
        self.task = SimpleNamespace(supervisor=SimpleNamespace(first_name="Alice"),
                                    instruction="Find my playlists", app_descriptions={"spotify": "Music"})

    def test_examples_are_paired_native_messages_with_identical_code(self):
        profile = render_profile(self.task, self.root)
        prefix = profile["prefix"]
        expected_code = re.findall(r"```python\n(.*?)```", self.source.read_text(), re.S)
        calls = [m for m in prefix if m["role"] == "assistant"]
        outputs = [m for m in prefix if m["role"] == "tool"]
        self.assertEqual(profile["example_count"], 2)
        self.assertEqual(len(calls), len(outputs))
        for code, call_message, output in zip(expected_code, calls, outputs):
            call = call_message["tool_calls"][0]
            self.assertEqual(json.loads(call["function"]["arguments"])["code"], code.strip())
            self.assertEqual(call["function"]["name"], TOOL_NAME)
            self.assertEqual(call["id"], output["tool_call_id"])
        self.assertEqual(outputs[0]["content"], "example apps")
        self.assertEqual(profile["query"], "Task: Find my playlists")
        self.assertIn('"description": "Music"', prefix[0]["content"])
        self.assertEqual(profile["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())

    def test_handoff_is_isolated_and_archived(self):
        archive = self.root / "task/agent_profile.json"
        profile = write_profile(self.task, self.root, self.root / "shared", "conversation/one", archive)
        handoff = profile_path(self.root / "shared", "conversation/one")
        self.assertEqual(json.loads(handoff.read_text()), profile)
        self.assertEqual(archive.read_bytes(), handoff.read_bytes())
        self.assertNotEqual(handoff, profile_path(self.root / "shared", "conversation/two"))

    def test_unpaired_example_is_rejected(self):
        self.source.write_text("USER:\nInstructions\nASSISTANT:\n```python\nprint(1)\n```\nUSER:\nTask: actual\n")
        with self.assertRaisesRegex(ValueError, "execution output"):
            render_profile(self.task, self.root)

    def test_multiple_code_blocks_are_rejected(self):
        self.source.write_text("USER:\nInstructions\nASSISTANT:\n```python\nprint(1)\n```\n```python\nprint(2)\n```\nUSER:\nOutput:\n1\nUSER:\nTask\n")
        with self.assertRaisesRegex(ValueError, "one paired Python action"):
            render_profile(self.task, self.root)


if __name__ == "__main__":
    unittest.main()
