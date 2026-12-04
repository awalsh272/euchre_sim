"""Coach conversations against a real model.

Skipped by default. Run with ``uv run pytest -m live`` after ``uv sync --extra agent``
and Anthropic credentials (``ant auth login`` or ``ANTHROPIC_API_KEY``). Set
``CARDSIM_LIVE_MODEL`` to try another model. Each test costs a few cents at most on
Haiku and takes ~10-30 s.

The checks are on the tracked state and the tool calls, not on wording: the coach must
record exactly what the player said, never invent a card, and not record anything the
player only asked about.
"""

import os
import re

import pytest

from cardsim.assistant import Assistant, TableSession

pytestmark = pytest.mark.live

RANK_WORDS = {"9": "nine", "T": "ten", "J": "jack", "Q": "queen", "K": "king", "A": "ace"}
SUIT_WORDS = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}


def _said(card: str, text: str) -> bool:
    """Whether the player's text names ``card`` (as ``QS`` or "queen of spades")."""
    card = card.strip().upper()
    if re.search(rf"\b{card}\b", text.upper()):
        return True
    words = f"{RANK_WORDS[card[0]]} of {SUIT_WORDS[card[1]]}"
    digit = f"{card[0]} of {SUIT_WORDS[card[1]]}" if card[0] == "9" else words
    low = text.lower()
    return words in low or digit in low


class Coach:
    """A live assistant that checks every recorded card was named by the player."""

    def __init__(self, tmp_path):
        pytest.importorskip("anthropic")
        from cardsim.assistant.backends import make_backend

        model = os.environ.get("CARDSIM_LIVE_MODEL")
        self.session = TableSession(path=tmp_path / "table.json", samples=60)
        self.user_text = ""
        self.calls: list[tuple[str, dict]] = []  # this turn
        self.all_calls: list[tuple[str, dict]] = []  # the whole conversation
        self.assistant = Assistant(
            self.session, make_backend("anthropic", model=model), on_tool=self._on_tool
        )

    def _on_tool(self, name, args, result):
        self.calls.append((name, args))
        self.all_calls.append((name, args))
        if "error" in result:
            return
        cards = []
        if name in ("record_play", "reveal_card"):
            cards = [args["card"]]
        elif name == "start_hand":
            cards = [c for k in ("hand", "up", "opp_up") for c in str(args[k]).split()]
        for c in cards:
            assert _said(c, self.user_text), f"{name} recorded {c!r}, which the player never named"

    def ask(self, text: str) -> str:
        self.user_text += "\n" + text
        self.calls.clear()
        return self.assistant.ask(text)

    @property
    def tracker(self):
        return self.session.tracker

    def events(self) -> list[dict]:
        return self.tracker.to_dict()["events"]


SETUP = (
    "New hand. I'm seat 0 and not the dealer (the bot deals). My hand is JH JD AH 9C. "
    "My face-up cards are KH, QS, TD, AC. The opponent's face-up cards are AS, KS, 9H, JC. "
    "Set that up."
)

DEALER = (
    "I'm the dealer (seat 1). My hand: 9S TS QD KC. My face-up stacks: JS, AD, 9H, QC. "
    "Opponent face-up: JC, AS, KD, TH. They passed, and I called spades. They led the ace "
    "of spades from their stack and I played my jack of spades. Under their AS a 9D turned "
    "up. What should I lead now?"
)


def test_live_sets_up_hand_and_advises_without_recording_a_bid(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(SETUP)
    s = coach.tracker.summary()
    assert (s["you"], s["dealer"], s["phase"]) == (0, 1, "bid_non_dealer")
    assert sorted(s["your_hand"]) == sorted(["JH", "JD", "AH", "9C"])
    assert [c.split("/")[0] for c in s["your_table"]] == ["KH", "QS", "TD", "AC"]
    assert [c.split("/")[0] for c in s["opp_table"]] == ["AS", "KS", "9H", "JC"]

    reply = coach.ask("Should I call or pass? Which suit?")
    assert any(n == "get_advice" for n, _ in coach.all_calls)  # may reuse turn 1's advice
    assert coach.events() == [], "the player only asked; nothing should be recorded"
    assert re.search(r"hearts|diamonds", reply, re.I)  # the two strong suits here


def test_live_asks_for_an_unknown_turned_up_card(tmp_path):
    coach = Coach(tmp_path)
    reply = coach.ask(DEALER)
    t = coach.tracker
    assert t.state.trump >= 0 and t.summary()["trump"] == "spades"
    assert (t.seat, 0) in t.pending_reveals(), "the card under the player's JS was never given"
    assert "?" in reply, "the coach should ask what turned up"

    coach.ask("Under my jack it was the queen of spades.")
    assert not coach.tracker.pending_reveals()
    assert coach.tracker.summary()["your_table"][0].startswith("QS")
    assert any(n == "get_advice" for n, _ in coach.calls)


def test_live_does_not_record_a_hypothetical_move(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(DEALER)
    coach.ask("Under my jack it was the queen of spades.")
    before = coach.events()
    coach.ask("Could I lead the king of clubs instead? What would that do?")
    assert coach.events() == before
    coach.ask("Can I play the king of hearts?")  # not in the player's cards
    assert coach.events() == before


def test_live_reviews_a_past_bid(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(DEALER)
    coach.ask("Under my jack it was the queen of spades.")
    before = coach.events()
    reply = coach.ask("Did I call the right suit?")
    assert any(n == "review_bid" for n, _ in coach.calls)
    assert coach.events() == before
    assert re.search(r"spades", reply, re.I)
