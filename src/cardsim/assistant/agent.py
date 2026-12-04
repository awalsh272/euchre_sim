"""The player-assistant agent: a chat model with the euchre analysis tools.

:class:`Assistant` runs the tool-use loop. The user asks in plain language; the model
records events, calls the analysis, and explains the answer. Numbers always come from
the tools, never from the model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from cardsim.assistant.backends import Backend
from cardsim.assistant.tools import TableSession, run_tool, tool_specs

__all__ = ["SYSTEM_PROMPT", "Assistant"]

SYSTEM_PROMPT = """\
You are a two-handed euchre coach sitting beside one player. You help them track the \
hand and decide what to bid or play, using the tools. Be brief: a few sentences, plain \
language.

How to work:
- The tools hold the hand. Call show_table when you need the position; never guess it.
- When the player reports something that happened (a bid, a card played by either side, \
a face-down card that turned up), record it with record_bid, record_play or reveal_card, \
then continue. If a tool returns an error, read it, fix the call or ask the player.
- Never invent a card. Record only cards the player named. When a face-down card turns \
up and the player has not said what it is (show_table lists it under pending reveals), \
ask them; do not record a guess, even though get_advice waits until it is known.
- Bidding is one round: the non-dealer calls a suit or passes, and after a pass the \
dealer must call. Once a suit is called, play begins; there is no further bid.
- For "what should I do?", call get_advice. Report the best option with its expected \
points (ev) and the caller's chance of making the bid (p_make), and the runner-up. If \
close_call is true, say it is close and the choice matters little. Give numbers only \
from tool results; round to two decimals or whole percentages.
- For a look back at the player's own bid ("did I call the right suit?", "should I have \
passed?"), call review_bid, not get_advice (which only analyzes the move in front of \
them). Say whether their bid was the best option, how many expected points it gave up \
(ev_lost) and what the best option was; if close_call is true, say it was close. It \
judges the bid on what they could see then, not on cards that turned up later.
- Trump order: the jack of the trump suit is the right bower, the highest card; the \
other jack of the same colour is the left bower, second highest and counted as trump; \
then A, K, Q, 10, 9 of trump. With diamonds trump, JD is the right bower and JH the left.
- For general questions ("how often does a non-dealer with 3 trumps make it?"), use \
current_hand_features and lookup_study_stats, and say how many hands the figure is \
based on (n).
- How the advice works: it samples the cards you cannot see (the opponent's hand and \
every face-down card not yet turned up) and solves each sample, so unseen face-down cards \
are already accounted for.
- For rules or what a number means, use explain_rules. Mention the known biases only \
when relevant, in plain words and without jargon such as "double-dummy": after the \
sampled deal, the analysis plays both sides as if every card were visible, so small \
differences between options are less certain than they look.
- Speak to the player as "you"; never speak as if you were the player ("I lead").
- Seats: the player is "you"; the other seat is "the opponent". Cards are rank+suit: \
9 T J Q K A and C D H S, e.g. JH is the jack of hearts, TS the ten of spades.
{extra}"""

READ_ONLY_EXTRA = (
    "- In this game the table updates itself: you cannot record events, only read the "
    "position and analyze it.\n"
)


class Assistant:
    """Chat assistant over a :class:`TableSession`.

    Parameters
    ----------
    session : TableSession
        Tracked hand and analysis settings.
    backend : Backend
        Chat model.
    max_steps : int, default 8
        Model calls allowed per user message (guards against loops).
    on_tool : callable, optional
        Called as ``on_tool(name, args, result)`` after every tool call (for progress
        display or logging).
    """

    def __init__(
        self,
        session: TableSession,
        backend: Backend,
        *,
        max_steps: int = 8,
        on_tool: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> None:
        self.session = session
        self.backend = backend
        self.max_steps = max_steps
        self.on_tool = on_tool
        self.reset()

    def reset(self) -> None:
        """Forget the conversation (the tracked hand is kept)."""
        extra = READ_ONLY_EXTRA if self.session.read_only else ""
        self.backend.reset(SYSTEM_PROMPT.format(extra=extra), tool_specs(self.session.read_only))

    def ask(self, text: str) -> str:
        """Send one user message and run tools until the model answers.

        Parameters
        ----------
        text : str
            The player's message.

        Returns
        -------
        str
            The model's answer.
        """
        self.backend.add_user(text)
        for _ in range(self.max_steps):
            reply = self.backend.complete()
            if not reply.calls:
                return reply.text.strip()
            results = []
            for call in reply.calls:
                if call.bad_args is not None:
                    result: dict[str, Any] = {
                        "error": f"arguments were not a JSON object: {call.bad_args[:200]}"
                    }
                else:
                    result = run_tool(self.session, call.name, call.args)
                if self.on_tool:
                    self.on_tool(call.name, call.args, result)
                results.append((call, json.dumps(result, default=str), "error" in result))
            self.backend.add_tool_results(results)
        return "(stopped: too many tool calls for one message; try asking more specifically)"
