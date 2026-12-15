"""Opt-in AppWorld prompt/context profile, separate from passive training tracing."""
from __future__ import annotations

import json
import os

from pydantic import BaseModel
from openjiuwen.core.context_engine import ContextEngine
from openjiuwen.core.context_engine.processor.base import ContextProcessor
from openjiuwen.core.foundation.llm import AssistantMessage, ToolMessage, UserMessage
from openjiuwen.core.foundation.llm.schema.tool_call import ToolCall
from openjiuwen.harness.prompts.builder import PromptMode, PromptSection
from openjiuwen.harness.prompts.sections import SectionName
from openjiuwen.harness.rails.base import DeepAgentRail

from agent_profile import appworld_system_prompt, profile_path

_sessions: dict[str, dict] = {}


def to_message(message):
    if message["role"] == "assistant":
        return AssistantMessage(content=message["content"], tool_calls=[
            ToolCall(id=call["id"], type="function", name=call["function"]["name"],
                     arguments=call["function"]["arguments"])
            for call in message.get("tool_calls", [])
        ])
    if message["role"] == "tool":
        return ToolMessage(content=message["content"], tool_call_id=message["tool_call_id"])
    return UserMessage(content=message["content"])


class AppWorldPromptConfig(BaseModel):
    pass


@ContextEngine.register_processor()
class AppWorldNativeWindow(ContextProcessor):
    """Seed examples once into real context, so SDK accounting includes them."""

    async def trigger_add_messages(self, context, messages_to_add, **kwargs):
        return context.session_id() in _sessions

    async def on_add_messages(self, context, messages_to_add, **kwargs):
        profile = _sessions[context.session_id()]
        incoming = [message for message in messages_to_add
                    if not (message.role == "user" and isinstance(message.content, str)
                            and message.content.startswith("<system-reminder>"))]
        if not incoming or context.get_messages():
            return None, incoming
        # JiuwenSwarm wraps the first user query in routing/language metadata.
        # The driver-authored query is available verbatim in the handoff file.
        if not incoming or any(message.role != "user" for message in incoming):
            raise ValueError("AppWorld context must start with its task query")
        # The initial batch may also contain a separate runtime reminder. Use
        # exactly one task query instead of retaining either host wrapper.
        return None, [to_message(m) for m in profile["prefix"]] + [
            UserMessage(content=profile["query"])
        ]

    async def trigger_get_context_window(self, context, context_window, **kwargs):
        return context.session_id() in _sessions

    async def on_get_context_window(self, context, context_window, **kwargs):
        # Runtime/git/workspace reminders are unrelated to the simulated apps.
        # Remove only the SDK's explicitly marked attachment; keep task messages,
        # all assistant calls and all tool outputs (including errors) unchanged.
        context_window.context_messages = [
            message for message in context_window.context_messages
            if not (message.role == "user" and isinstance(message.content, str)
                    and message.content.startswith("<system-reminder>"))
        ]
        return None, context_window

    def save_state(self):
        return {}

    def load_state(self, state):
        pass


class AppWorldPromptRail(DeepAgentRail):
    priority = -1100

    def init(self, agent):
        self.enabled = os.environ.get("AW_AGENT_PROFILE", "tina") == "appworld_native"
        if not self.enabled:
            return
        self.agent = agent
        react = agent.react_agent
        config = react.config.model_copy()
        processors = list(config.context_processors or [])
        processors.append((AppWorldNativeWindow.processor_type(), AppWorldPromptConfig()))
        config.configure_context_processors(processors)
        react.configure(config)
        self.set_prompt()

    def set_prompt(self):
        builder = self.agent.system_prompt_builder
        identity = builder.get_section(SectionName.IDENTITY)
        system_prompt = appworld_system_prompt()
        builder.add_section(PromptSection(
            name=SectionName.IDENTITY,
            content={"en": system_prompt, "cn": system_prompt},
            priority=identity.priority if identity else 10,
        ))
        builder.mode = PromptMode.NONE

    async def before_invoke(self, ctx):
        if not self.enabled:
            return
        root = os.environ.get("AW_APPWORLD_PROFILE_ROOT") or os.environ.get("AW_EDGETRL_TRACE_ROOT")
        if not root or ctx.session is None:
            raise ValueError("appworld_native requires a shared profile root and SDK session")
        path = profile_path(root, ctx.inputs.conversation_id)
        profile = json.loads(path.read_text())
        if profile["profile"] != "appworld_native" or profile["conversation_id"] != ctx.inputs.conversation_id:
            raise ValueError("AppWorld prompt handoff does not match conversation")
        if (os.environ.get("AW_APPWORLD_PROMPT_ADDENDUM_FILE")
                and profile.get("system_prompt") != appworld_system_prompt()):
            raise ValueError("AppWorld agent prompt differs from the driver profile")
        _sessions[ctx.session.get_session_id()] = profile
        self.set_prompt()

    async def before_model_call(self, ctx):
        if self.enabled:
            self.set_prompt()

    async def after_invoke(self, ctx):
        if self.enabled and ctx.session is not None:
            _sessions.pop(ctx.session.get_session_id(), None)
