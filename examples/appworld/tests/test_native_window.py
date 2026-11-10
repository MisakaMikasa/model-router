"""Run in the pinned JiuwenSwarm environment; no servers or API calls needed."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openjiuwen.core.foundation.llm import AssistantMessage, ToolMessage, UserMessage

spec = importlib.util.spec_from_file_location(
    "native_window_test_rail", Path(__file__).resolve().parents[1] / "appworld_prompt/rail.py")
rail = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rail)


class NativeWindowTests(unittest.IsolatedAsyncioTestCase):
    async def test_runtime_then_query_seeds_once_and_preserves_real_tool_history(self):
        context = SimpleNamespace(session_id=lambda: "session-one", get_messages=lambda: stored)
        stored = []
        rail._sessions["session-one"] = {
            "prefix": [{"role": "user", "content": "Official example"}], "query": "Actual task",
        }
        self.addCleanup(rail._sessions.clear)
        processor = rail.AppWorldNativeWindow(rail.AppWorldPromptConfig())

        async def add(messages):
            if await processor.trigger_add_messages(context, messages):
                _, messages = await processor.on_add_messages(context, messages)
            stored.extend(messages)

        await add([UserMessage(content="<system-reminder>Host workspace</system-reminder>")])
        self.assertEqual(stored, [])  # A reminder must not consume the initial-query hook.
        await add([UserMessage(content='Host JSON wrapper around Actual task')])
        self.assertEqual([m.content for m in stored], ["Official example", "Actual task"])
        assistant = AssistantMessage(content="Actual action")
        output = ToolMessage(content="<system-reminder>This is real tool output", tool_call_id="live-call")
        await add([assistant, output])
        await add([UserMessage(content="Continue working")])
        self.assertIs(stored[2], assistant)
        self.assertIs(stored[3], output)
        self.assertEqual(len(stored), 5)

    async def test_inactive_context_does_not_change(self):
        processor = rail.AppWorldNativeWindow(rail.AppWorldPromptConfig())
        context = SimpleNamespace(session_id=lambda: "not-appworld", get_messages=lambda: [])
        self.assertFalse(await processor.trigger_add_messages(context, [UserMessage(content="Hello")]))


if __name__ == "__main__":
    unittest.main()
