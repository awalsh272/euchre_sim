"""LLM player-assistant: a chat model driving the euchre analysis tools.

See :mod:`cardsim.assistant.agent` (the loop), :mod:`cardsim.assistant.tools` (what
the model can call) and :mod:`cardsim.assistant.backends` (Claude, OpenAI-compatible
endpoints, and a scripted backend for tests).
"""

from cardsim.assistant.agent import SYSTEM_PROMPT, Assistant
from cardsim.assistant.backends import (
    AnthropicBackend,
    OpenAICompatBackend,
    ScriptedBackend,
    make_backend,
)
from cardsim.assistant.tools import TableSession, run_tool, tool_specs

__all__ = [
    "SYSTEM_PROMPT",
    "AnthropicBackend",
    "Assistant",
    "OpenAICompatBackend",
    "ScriptedBackend",
    "TableSession",
    "make_backend",
    "run_tool",
    "tool_specs",
]
