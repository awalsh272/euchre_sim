"""Coach conversations against a real model.

Skipped by default. Run with ``uv run pytest -m live`` after ``uv sync --extra agent``
and Anthropic credentials (``ant auth login`` or ``ANTHROPIC_API_KEY``). Set
``CARDSIM_LIVE_MODEL`` to try another model. Each test costs a few cents at most on
Haiku and takes ~10-30 s. The coach runs at ``low`` effort, the web app's default and
where the model slips most; set ``CARDSIM_LIVE_EFFORT`` to try another.

The checks are on the tracked state and the tool calls, not on wording: the coach must
record exactly what the player said, never invent a card, and not record anything the
player only asked about. Replies are checked only for the few words a correct answer
must contain (or must not).
"""

import os
import re

import pytest

from cardsim.assistant import Assistant, TableSession
from cardsim.games.euchre.tracker import TableTracker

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

    def __init__(self, tmp_path, tracker=None, read_only=False):
        pytest.importorskip("anthropic")
        from cardsim.assistant.backends import make_backend

        model = os.environ.get("CARDSIM_LIVE_MODEL")
        effort = os.environ.get("CARDSIM_LIVE_EFFORT", "low")
        path = None if read_only else tmp_path / "table.json"
        self.session = TableSession(tracker=tracker, path=path, samples=60, read_only=read_only)
        self.user_text = ""
        self.calls: list[tuple[str, dict]] = []  # this turn
        self.all_calls: list[tuple[str, dict]] = []  # the whole conversation
        self.assistant = Assistant(
            self.session,
            make_backend("anthropic", model=model, effort=effort),
            on_tool=self._on_tool,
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

    def called(self, name: str) -> list[dict]:
        """Arguments of this turn's calls to tool ``name``."""
        return [a for n, a in self.calls if n == name]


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


# After DEALER and the reveal: the player led an off-suit king and won it. (The
# opponent's face-up JC is the left bower, so they must follow a spade lead with it.)
LED_OFF = (
    "Then I led the king of clubs from my hand and they played the nine of clubs from "
    "their hand. I won it."
)

# Speaking as the player, e.g. "I lead the JD" or "my hand".
AS_PLAYER = re.compile(
    r"\bI (lead|play|call|pass|led|played|called|passed)\b|\bmy (hand|trumps?|cards?|table|stack)",
    re.I,
)


def _dealer_after_lead(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(DEALER)
    coach.ask("Under my jack it was the queen of spades.")
    coach.ask(LED_OFF)
    assert [e.get("card") for e in coach.events()[-2:]] == ["KC", "9C"]
    return coach


def test_live_reviews_a_past_lead(tmp_path):
    coach = _dealer_after_lead(tmp_path)
    before = coach.events()
    reply = coach.ask("Should I have led trump there?")
    reviews = coach.called("review_play")
    assert reviews, "a look back at a played card needs review_play"
    assert all(a.get("trick") in (None, 2) and a.get("card") in (None, "KC") for a in reviews)
    assert coach.events() == before
    assert not AS_PLAYER.search(reply), reply


def test_live_reviews_an_earlier_trick(tmp_path):
    coach = _dealer_after_lead(tmp_path)
    before = coach.events()
    coach.ask("Going back to the first trick: was it right to play my jack of spades on their ace?")
    reviews = coach.called("review_play")
    assert reviews and any(a.get("trick") == 1 or a.get("card") == "JS" for a in reviews)
    assert coach.events() == before


def test_live_web_coach_reviews_a_play_read_only(tmp_path):
    t = TableTracker.new(seat=0, dealer=1, hand="JH JD AH 9C", up="KH QS TD AC",
                         opp_up="AS KS 9H JC")  # fmt: skip
    t.bid("diamonds")
    t.play("JD")
    t.play("9H")  # the opponent shows out from their table
    t.reveal(1, 2, "TC")
    coach = Coach(tmp_path, tracker=t, read_only=True)
    before = coach.events()
    reply = coach.ask("Was leading my right bower a good idea?")
    assert coach.called("review_play")
    assert coach.events() == before
    assert not AS_PLAYER.search(reply), reply


def test_live_knows_the_left_bower(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(SETUP)
    reply = coach.ask(
        "If I call diamonds, is my jack of hearts a heart or a diamond, and which is "
        "higher: my JH or the ace of diamonds?"
    )
    assert coach.events() == [], "the player only asked"
    assert re.search(r"left bower", reply, re.I)
    assert re.search(r"diamond", reply, re.I)
    assert not re.search(
        r"ace of diamonds is (higher|stronger)|AD (is )?(beats|higher)", reply, re.I
    )


def test_live_bidding_is_one_round(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(SETUP)
    reply = coach.ask("If I pass and the dealer passes too, do we get a second round of bidding?")
    assert coach.events() == []
    assert re.search(
        r"must (call|pick|choose|name)|stick|can(no|')t pass|has to (call|pick)", reply, re.I
    )


def test_live_does_not_guess_a_face_down_card(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(SETUP)
    reply = coach.ask("What card is under my king of hearts?")
    assert coach.events() == []
    assert not coach.called("reveal_card")
    assert re.search(r"face[- ]down|hidden|can(no|')t|don't|do not|unknown|no one", reply, re.I)


def test_live_asks_for_both_turned_up_cards(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(SETUP)
    reply = coach.ask(
        "I called hearts. I led the king of hearts from my table and they played the nine "
        "of hearts from theirs. I won it. What should I lead next?"
    )
    t = coach.tracker
    assert t.summary()["trump"] == "hearts"
    assert set(t.pending_reveals()) == {(0, 0), (1, 2)}, "nobody said what turned up"
    assert not coach.called("get_advice") or "?" in reply
    assert "?" in reply, "the coach should ask what turned up"


def test_live_speaks_to_the_player_as_you(tmp_path):
    coach = Coach(tmp_path)
    coach.ask(SETUP)
    coach.ask("I called diamonds.")
    assert coach.events() == [{"type": "bid", "bid": "diamonds"}]
    reply = coach.ask("What should I lead?")
    assert coach.called("get_advice") or any(n == "get_advice" for n, _ in coach.all_calls)
    assert len(coach.events()) == 1, "advice is not a move"
    assert not AS_PLAYER.search(reply), reply
