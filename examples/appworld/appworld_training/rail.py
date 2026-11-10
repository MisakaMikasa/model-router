"""Observe AppWorld model/tool calls; do not alter agent data or decisions."""
import logging

from openjiuwen.harness.rails.base import DeepAgentRail
from edgetrl_training import runtime


class AppWorldTrainingRail(DeepAgentRail):
    priority: int = 1

    def init(self, agent):
        runtime.register()

    async def before_invoke(self, ctx):
        logging.getLogger(__name__).debug("Training bind: conversation=%s has_session=%s",
                                         getattr(ctx.inputs, "conversation_id", None), ctx.session is not None)
        if ctx.session is None:
            return
        try:
            state = runtime.bind(ctx.inputs.conversation_id, ctx.session)
            if state:
                logging.getLogger(__name__).info("AppWorld training bound session %s", state["session_id"])
            ctx.extra["appworld_training"] = state
        except Exception:
            logging.getLogger(__name__).exception("Training binding failed; agent continues")

    async def after_invoke(self, ctx):
        if ctx.session is not None:
            runtime.unbind(ctx.session)

    async def after_tool_call(self, ctx):
        state = runtime.lookup(ctx.session) or ctx.extra.get("appworld_training")
        if state:
            runtime.tool_result(ctx, state)

    # The SDK always fires after_tool_call for a final failed attempt too.
    # Recording on_tool_exception as well duplicates the model-facing result.
    # Intermediate retries skip after_tool_call and must not be recorded.
