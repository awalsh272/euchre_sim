"""LLM player-assistant: a chat model driving the euchre analysis tools.

See :mod:`cardsim.assistant.agent` (the loop), :mod:`cardsim.assistant.two_handed.tools` (what
the model can call), :mod:`cardsim.assistant.coaches` (versioned prompts and
settings) and :mod:`cardsim.assistant.backends` (Claude, OpenAI-compatible
endpoints, and a scripted backend for tests).
"""

from cardsim.assistant.agent import SYSTEM_PROMPT, Assistant
from cardsim.assistant.backends import (
    AnthropicBackend,
    OpenAICompatBackend,
    ScriptedBackend,
    make_backend,
)
from cardsim.assistant.coaches import DEFAULT_COACH_VERSION, CoachConfig, list_versions
from cardsim.assistant.two_handed.tools import TableSession, run_tool, tool_specs

__all__ = [
    "DEFAULT_COACH_VERSION",
    "SYSTEM_PROMPT",
    "AnthropicBackend",
    "Assistant",
    "CoachConfig",
    "OpenAICompatBackend",
    "ScriptedBackend",
    "TableSession",
    "list_versions",
    "make_backend",
    "run_tool",
    "tool_specs",
]
