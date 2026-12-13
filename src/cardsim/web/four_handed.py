"""The four-handed web game: the human (South) and a bot partner against two bots.

:class:`FourHandedWebGame` holds the true deal, a
:class:`~cardsim.games.euchre.four_handed.tracker.FourHandedTracker` of the human's view
(all the hint and the review ever see), the team scores and a log. It has the same
interface as the two-handed :class:`~cardsim.web.two_handed.WebGame`, so
:mod:`cardsim.web.server` serves either; :class:`~cardsim.web.variants.VariantGames`
holds one of each per session.

The coach is the four-handed coach line (:mod:`cardsim.assistant.four_handed.tools`,
versions ``4h-X.Y.Z``), read-only like the two-handed one; the chat itself is the
shared :class:`~cardsim.web.coach.CoachChat`.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from cardsim.analysis.four_handed.advice import advise
from cardsim.assistant.backends import Backend
from cardsim.assistant.four_handed.tools import FourHandedSession, hand_review
from cardsim.core.cards import iter_bits
from cardsim.games.euchre.four_handed.agents import CFRBidderAgent, HeuristicAgent, PIMCAgent
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    ORDER_ALONE,
    ORDER_UP,
    PASS,
    SEAT_NAMES,
    FourHandedEuchre,
    FourHandedState,
    Phase,
    trick_seats,
    trick_winner,
)
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker, bid_name, parse_bid
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.two_handed.tracker import parse_card
from cardsim.web.coach import CoachChat
from cardsim.web.hand_log import HandLog, HandRecorder

__all__ = [
    "BIDDERS",
    "BOTS",
    "BOT_LABELS",
    "FourHandedWebGame",
    "deal_from_record",
    "deal_record",
    "warm_up",
]

BIDDERS = ("cfr", "heuristic")
"""tuple of str: bidding for the PIMC bots, the hint, the review and the coach."""


def _pimc_bot(bidder: str) -> Any:
    return CFRBidderAgent(n_worlds=50) if bidder == "cfr" else PIMCAgent(n_worlds=50)


BOTS: dict[str, Callable[[str], Any]] = {
    "pimc": _pimc_bot,
    "heuristic": lambda bidder: HeuristicAgent(),
}
"""dict: bot name -> factory taking the bidder, used for all three bot seats. ``pimc``
plays each card by sampling the cards it cannot see and bids by the trained CFR bidder
(method M2, :class:`CFRBidderAgent`, sampling its mixed strategy from the game's seeded
random generator), or by point count with ``bidder="heuristic"``; ``heuristic`` bids by
point count and plays by simple partner-aware rules (method M0) whatever the bidder."""

BOT_LABELS = {"pimc": "PIMC bots", "heuristic": "Heuristic bots"}
"""dict: bot name -> menu label (``pimc`` gets its bidding added, see :meth:`view`)."""

SETUP_KEYS = {"hand": 5, "upcard": 1, "left": 5, "partner": 5, "right": 5}
"""dict: practice-setup group -> most cards (``left`` is West, ``right`` East)."""


class FourHandedWebGame(HandRecorder, CoachChat):
    """The human at South with a bot partner (North) against bots West and East.

    Parameters
    ----------
    game : FourHandedEuchre, optional
        Rules (default: stick the dealer, play to 10).
    seed : int, optional
        Random seed for deals and the bots.
    samples : int, default 200
        Worlds per hint and per review decision.
    bot : str, default "pimc"
        The bots (all three seats), a key of :data:`BOTS`; an unknown name falls back
        to ``"pimc"`` (the two-handed ``rules`` bot has no four-handed version).
    bidder : {"cfr", "heuristic"}, default "cfr"
        Bidding of the PIMC bots and of the advice: ``"cfr"`` is the trained CFR
        bidder (the hint, the review and the coach recommend its bids),
        ``"heuristic"`` the point count with bids judged by expected points.
    results_dir : str, default "results"
        Study results (for the dashboard).
    backend_factory : callable, optional
        Returns a chat backend for the coach (called with the chosen
        :class:`~cardsim.assistant.coaches.CoachConfig` when ``coach_source`` is set);
        ``None`` disables the coach.
    coach_effort : str, optional
        Reasoning effort for the coach; default the coach version's own.
    coach_max_steps : int, default 8
        Model calls the coach may make per question.
    lock_effort : bool, default False
        Ignore effort changes from the page.
    coach_source : CoachSource, optional
        Picks the four-handed coach version when the conversation starts (a
        :class:`~cardsim.assistant.registry.CoachSource` with ``line="four_handed"``).
    tracer : Tracer, optional
        Traces every coach question.
    hand_log : HandLog, optional
        Logs every match hand when it ends (see :mod:`cardsim.web.hand_log`).
    """

    human = 0

    def __init__(
        self,
        game: FourHandedEuchre | None = None,
        *,
        seed: int | None = None,
        samples: int = 200,
        bot: str = "pimc",
        bidder: str = "cfr",
        results_dir: str = "results",
        backend_factory: Callable[..., Backend] | None = None,
        coach_effort: str | None = None,
        coach_max_steps: int = 8,
        lock_effort: bool = False,
        coach_source: Any = None,
        tracer: Any = None,
        hand_log: HandLog | None = None,
    ) -> None:
        self.game = game or FourHandedEuchre()
        self.rng = np.random.default_rng(seed)
        if bidder not in BIDDERS:
            raise ValueError(f"bidder must be one of {BIDDERS}")
        self.bidder = bidder
        self.samples = samples
        self.session = FourHandedSession(game=self.game, samples=samples, fixed_samples=True,
                                         read_only=True, results_dir=results_dir,
                                         bidder=bidder)  # fmt: skip
        self.set_bot(bot if bot in BOTS else "pimc")
        self.lock = threading.Lock()
        self.results_dir = results_dir
        self._init_coach(line="four_handed", backend_factory=backend_factory,
                         coach_effort=coach_effort, coach_max_steps=coach_max_steps,
                         lock_effort=lock_effort, coach_source=coach_source,
                         tracer=tracer)  # fmt: skip
        self.scores = [0.0, 0.0]  # per side: 0 is the human's
        self.hand_no = 0
        self.dealer = int(self.rng.integers(4))
        self.practice = False
        self.setup: dict[str, Any] | None = None
        self._paused: dict[str, Any] | None = None
        self._init_hand_log(hand_log, "four_handed")
        self.new_hand()

    # ------------------------------------------------------------------ hands
    @property
    def match_over(self) -> bool:
        """bool: Whether a side has reached the target score."""
        return max(self.scores) >= self.game.config.target_score

    def new_hand(self, reset: bool = False, setup: dict[str, Any] | None = None) -> None:
        """Deal the next hand (the deal passes to the left); ``reset`` starts a new match.

        Parameters
        ----------
        reset : bool, default False
            Zero the scores first.
        setup : dict, optional
            A practice deal instead of the next match hand. Keys, all optional:
            ``hand`` (your 5 cards), ``upcard`` (1 card), ``left``, ``partner`` and
            ``right`` (those seats' hands, hidden from you), each a list of card names
            or a space-separated string; ``dealer`` is ``"you"``, ``"left"``,
            ``"partner"`` or ``"right"`` (default: the current dealer). Cards not given
            are dealt at random. A practice hand does not change the match score or the
            dealer rotation; starting one mid-hand pauses that hand, and the next call
            without ``setup`` resumes it.

        Raises
        ------
        ValueError
            If the setup names an unknown or repeated card, or too many in a group.
        """
        if setup is not None:
            state = self._deal_setup(setup)
            if not self.practice:
                self._paused = self._snapshot()
            self.state, self.setup, self.practice = state, setup, True
        else:
            paused, self._paused = self._paused, None
            was_practice, self.practice = self.practice, False
            if was_practice and paused and not reset and paused["state"].phase != Phase.DONE:
                self._restore(paused)
                return
            self._log_leave_hand(was_practice, paused)
            if reset or self.match_over:
                self.scores = [0.0, 0.0]
                self.hand_no = 0
            if self.hand_no > 0:
                self.dealer = (self.dealer + 1) & 3
            self.hand_no += 1
            self.state = self.game.new_state(self.rng, dealer=self.dealer)
        s = self.state
        hand = [EUCHRE_SPEC.name(c) for c in iter_bits(s.hands[self.human])]
        up = EUCHRE_SPEC.name(s.upcard)
        self.tracker = FourHandedTracker.new(self.human, s.dealer, hand, up, game=self.game)
        self.session.tracker = self.tracker
        self._reset_coach()
        what = "Practice deal (not scored)" if self.practice else f"Hand {self.hand_no}"
        self.log: list[str] = [f"{what}: {self._who(s.dealer)} dealt; "
                               f"{EUCHRE_SPEC.name(s.upcard)} turned up."]  # fmt: skip
        self.last_trick: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self._log_hand_start()
        self._advance()

    def set_bot(self, name: str) -> None:
        """Change the bots (all three seats) from their next move on.

        Parameters
        ----------
        name : str
            A key of :data:`BOTS`.

        Raises
        ------
        ValueError
            If the name is unknown.
        """
        if name not in BOTS:
            raise ValueError(f"unknown bot {name!r}; choose from {', '.join(BOTS)}")
        self.bot_name, self.bot = name, BOTS[name](self.bidder)
        # a pass is valued with the bidding the bots at the table actually use
        self.session.pass_mode = "heuristic" if name == "heuristic" else self.bidder
        self.session._review = None

    def _snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "tracker": self.tracker, "log": self.log,
                "last_trick": self.last_trick, "result": self.result,
                "history": self.history, "hand_rec": self._rec}  # fmt: skip

    def _restore(self, snap: dict[str, Any]) -> None:
        self.state, self.tracker = snap["state"], snap["tracker"]
        self.log = [*snap["log"], "Back to the match."]
        self.last_trick, self.result = snap["last_trick"], snap["result"]
        self.history = snap["history"]
        self._rec = snap.get("hand_rec")
        self.session.tracker = self.tracker
        self._reset_coach()

    def _undo_point(self) -> dict[str, Any]:
        tracker = copy.deepcopy(self.tracker, {id(self.game): self.game})
        return {"state": self.state, "tracker": tracker, "log": list(self.log),
                "last_trick": self.last_trick, "result": self.result,
                "scores": list(self.scores)}  # fmt: skip

    def undo(self, to: int | None = None) -> None:
        """Take back the human's moves in this hand, and the bots' replies to them.

        Parameters
        ----------
        to : int, optional
            Go back to just before the human's move number ``to`` (see
            ``undo_points`` in :meth:`view`). Default: the last move.

        Raises
        ------
        ValueError
            If there is nothing to undo or ``to`` is out of range.
        """
        if not self.history:
            raise ValueError("nothing to undo in this hand")
        i = len(self.history) - 1 if to is None else int(to)
        if not 0 <= i < len(self.history):
            raise ValueError(f"undo point {i} out of range 0..{len(self.history) - 1}")
        snap = self.history[i]
        self._log_undo(i, snap)
        del self.history[i:]
        self.state, self.tracker = snap["state"], snap["tracker"]
        self.log, self.last_trick = snap["log"], snap["last_trick"]
        self.result, self.scores = snap["result"], snap["scores"]
        self.session.tracker = self.tracker
        self._reset_coach()

    def _seat(self, rel: str) -> int:
        return {"you": 0, "left": 1, "partner": 2, "right": 3}[rel]

    def _deal_setup(self, setup: dict[str, Any]) -> FourHandedState:
        """Build a bidding state from a practice setup, dealing the rest at random."""
        groups: dict[str, list[int]] = {}
        for key, most in SETUP_KEYS.items():
            raw = setup.get(key) or []
            names = raw.split() if isinstance(raw, str) else list(raw)
            if len(names) > most:
                raise ValueError(f"{key}: at most {most} card{'s' if most > 1 else ''}")
            groups[key] = [parse_card(str(c)) for c in names]
        given = [c for g in groups.values() for c in g]
        if len(set(given)) != len(given):
            dup = sorted({EUCHRE_SPEC.name(c) for c in given if given.count(c) > 1})
            raise ValueError(f"card used twice: {' '.join(dup)}")
        rest = [int(c) for c in self.rng.permutation(
            [c for c in range(EUCHRE_SPEC.size) if c not in given])]  # fmt: skip

        def fill(cards: list[int], n: int) -> list[int]:
            out = list(cards)
            while len(out) < n:
                out.append(rest.pop())
            return out

        hands: list[list[int]] = [[], [], [], []]
        for key in ("hand", "left", "partner", "right"):
            q = self._seat("you" if key == "hand" else key)
            hands[q] = fill(groups[key], 5)
        upcard = fill(groups["upcard"], 1)[0]
        kitty = fill([], 3)
        who = setup.get("dealer")
        if who not in (None, "", "you", "left", "partner", "right"):
            raise ValueError("dealer must be 'you', 'left', 'partner' or 'right'")
        dealer = self.dealer if not who else self._seat(who)
        return self.game.state_from_cards(dealer, tuple(hands), upcard, kitty)  # type: ignore[arg-type]

    def _who(self, seat: int) -> str:
        if seat == self.human:
            return "You"
        return f"{SEAT_NAMES[seat]} (partner)" if self._rel(seat) == "partner" else SEAT_NAMES[seat]

    def _rel(self, seat: int) -> str:
        return ("you", "left", "partner", "right")[(seat - self.human) & 3]

    def _apply(self, action: int) -> None:
        before = self.state
        seat = before.to_act
        self.state = self.game.apply(before, action)
        who = self._who(seat)
        if before.phase in (Phase.BID_R1, Phase.BID_R2):
            name = bid_name(action)
            self.tracker.bid(name)
            if action == PASS:
                self.log.append(f"{who} passed.")
            elif action in (ORDER_UP, ORDER_ALONE):
                dealer = "you" if before.dealer == self.human else self._who(before.dealer)
                alone = (" and go" if seat == self.human else " and goes") + " alone"
                alone = alone if action == ORDER_ALONE else ""
                self.log.append(f"{who} ordered up {EUCHRE_SPEC.name(before.upcard)} "
                                f"(to {dealer}){alone}.")  # fmt: skip
            else:
                alone = action >= CALL_ALONE_BASE
                suit = SUIT_NAMES[action - (CALL_ALONE_BASE if alone else CALL_BASE)]
                self.log.append(f"{who} called {suit}{' alone' if alone else ''}.")
            if self.state.out >= 0 and before.out < 0:
                self.log.append(f"{self._who(self.state.out)} sits this hand out.")
        elif before.phase == Phase.DISCARD:
            if seat == self.human:
                self.tracker.discard(EUCHRE_SPEC.name(action))
                self.log.append(f"You discarded {EUCHRE_SPEC.name(action)}.")
            else:
                self.tracker.discard()
                self.log.append(f"{who} picked up and discarded.")
        else:
            name = EUCHRE_SPEC.name(action)
            self.tracker.play(name)
            self.log.append(f"{who} played {name}.")
            if not self.state.trick or self.state.phase == Phase.DONE:  # trick complete
                seats = trick_seats(before.leader, before.out)
                cards = [*before.trick, action]
                won = [a - b for a, b in zip(self.state.tricks_won, before.tricks_won, strict=True)]
                winner = seats[trick_winner(cards, before.trump)]
                assert won[winner & 1] == 1
                self.last_trick = {
                    "cards": [{"who": self._rel(q), "card": EUCHRE_SPEC.name(c)}
                              for q, c in zip(seats, cards, strict=True)],
                    "winner": self._rel(winner),
                    "our_side": (winner & 1) == (self.human & 1),
                }  # fmt: skip
                self.log.append(f"{self._who(winner)} won the trick.")
        if self.state.phase == Phase.DONE:
            self._finish()
            self._log_hand_end()

    def _finish(self) -> None:
        s = self.state
        pts = self.game.returns(s)
        us, them = self.human & 1, 1 - (self.human & 1)
        if s.maker < 0:
            self.log.append("Everyone passed: no points.")
            self.result = {"points": {"us": 0.0, "them": 0.0}, "maker": None}
            return
        if not self.practice:
            self.scores[us] += pts[self.human]
            self.scores[them] += pts[(self.human + 1) & 3]
        tricks = s.tricks_won[s.maker & 1]
        made = pts[s.maker] > 0
        alone = " alone" if s.alone else ""
        outcome = ("marched" if tricks == 5 else "made it") if made else "were euchred"
        maker = self._who(s.maker)
        self.log.append(
            f"{maker} made {SUIT_NAMES[s.trump]}{alone}: {tricks} tricks, {outcome}. "
            f"Us +{pts[self.human]:g}, them +{pts[(self.human + 1) & 3]:g}."
        )
        self.result = {"points": {"us": pts[self.human], "them": pts[(self.human + 1) & 3]},
                       "maker": self._rel(s.maker), "maker_tricks": tricks}  # fmt: skip
        if self.match_over and not self.practice:
            won = self.scores[us] > self.scores[them]
            self.log.append(f"{'Your' if won else 'The other'} side wins the match.")

    def _advance(self) -> None:
        while self.state.phase != Phase.DONE and self.state.to_act != self.human:
            self._apply(self.bot.act(self.game, self.state, self.rng))

    def act(self, move: str) -> None:
        """Make the human's move and let the bots play on to the human's next turn.

        Parameters
        ----------
        move : str
            A bid (``"pass"``, ``"order up"``, ``"hearts alone"`` ...) or a card name
            (to discard or play), as in :meth:`view`'s ``legal_moves``.

        Raises
        ------
        ValueError
            If it is not the human's turn or the move is illegal.
        """
        legal = self.tracker.legal_moves()
        if not legal:
            raise ValueError("it is not your turn")
        if move not in legal:
            raise ValueError(f"{move!r} is not legal now; legal: {', '.join(legal)}")
        bidding = self.state.phase in (Phase.BID_R1, Phase.BID_R2)
        action = parse_bid(move) if bidding else parse_card(move)
        self.history.append(self._undo_point())
        self._log_move(move)
        self._apply(action)
        self._advance()

    # -------------------------------------------------------------- hand log
    def _deal_record(self, state: FourHandedState) -> dict[str, Any]:
        """Return the true deal as card names (see :func:`deal_from_record`)."""
        return deal_record(state)

    def _score_view(self, scores: list[float]) -> dict[str, float]:
        us = self.human & 1
        return {"us": scores[us], "them": scores[1 - us]}

    def _log_settings(self) -> dict[str, Any]:
        return {"bot": self.bot_name, "bidder": self.session.bidder,
                "pass_mode": self.session.pass_mode,
                "samples": self.session.samples}  # fmt: skip

    def _is_done(self, state: FourHandedState) -> bool:
        return state.phase == Phase.DONE

    # ------------------------------------------------------------------ views
    def view(self) -> dict[str, Any]:
        """Return everything the page shows (the human's view only).

        Returns
        -------
        dict
            :meth:`FourHandedTracker.summary` fields plus ``scores`` (``us`` and
            ``them``), ``target``, ``hand_no``, ``log``, ``last_trick`` (the cards with
            who played them, the ``winner`` and ``our_side``), ``result``,
            ``match_over``, ``coach`` (whether a chat backend is configured),
            ``coach_error``, ``coach_effort``, ``coach_effort_locked``, ``bot``,
            ``bots``, ``practice``, ``setup`` and ``undo_points`` (as in the two-handed
            game).
        """
        v = self.tracker.summary()
        us, them = self.human & 1, 1 - (self.human & 1)
        v.update(
            scores={"us": self.scores[us], "them": self.scores[them]},
            target=self.game.config.target_score,
            hand_no=self.hand_no,
            log=list(self.log),
            last_trick=self.last_trick,
            result=self.result,
            match_over=self.match_over,
            **self._coach_view(),
            bot=self.bot_name,
            bots=self._bot_labels(),
            bidder=self.bidder,
            practice=self.practice,
            setup=self.setup,
            undo_points=[{"to": i, "log_index": len(p["log"])} for i, p in enumerate(self.history)],
        )
        return v

    def _bot_labels(self) -> dict[str, str]:
        bids = "CFR bids" if self.bidder == "cfr" else "point-count bids"
        return {**BOT_LABELS, "pimc": f"{BOT_LABELS['pimc']} ({bids})"}

    def _clamp_samples(self, samples: int | None) -> int:
        return max(10, min(int(samples or self.session.samples), self.session.max_samples))

    def hint(self, samples: int | None = None) -> dict[str, Any]:
        """Analyze the human's current decision (see :func:`advise`).

        Bids are recommended by the game's ``bidder``, and a pass is valued with the
        bidding of the bots at the table, as the coach does.
        """
        self._log_help("hint")
        return advise(self.tracker, n_samples=self._clamp_samples(samples),
                      bidder=self.session.bidder, pass_mode=self.session.pass_mode)  # fmt: skip

    def review(self, samples: int | None = None) -> dict[str, Any]:
        """Review the human's decisions this hand (see :func:`hand_review`).

        The same cached review as the coach's ``review_hand`` tool, so the page's chart
        and the coach's assessment give the same figures.

        Parameters
        ----------
        samples : int, optional
            Worlds per decision analysis (the hint's setting, so the figures match).

        Returns
        -------
        dict
            :func:`~cardsim.analysis.four_handed.review.review_hand` output.

        Raises
        ------
        ValueError
            If the human has made no decision yet this hand.
        """
        if samples:
            self.session.samples = self._clamp_samples(samples)
        self._log_help("review")
        out = hand_review(self.session)
        self._review_done()  # allows the coach's write-up
        return out


def deal_record(state: FourHandedState) -> dict[str, Any]:
    """Return a dealt state's cards as names, for a hand record.

    Parameters
    ----------
    state : FourHandedState
        A state at the start of bidding.

    Returns
    -------
    dict
        ``dealer``, ``hands`` (per seat), ``upcard`` and ``kitty`` (the other three).
    """
    name = EUCHRE_SPEC.name
    return {"dealer": int(state.dealer),
            "hands": [[name(c) for c in iter_bits(h)] for h in state.hands],
            "upcard": name(state.upcard),
            "kitty": [name(c) for c in iter_bits(state.kitty)]}  # fmt: skip


def deal_from_record(game: FourHandedEuchre, deal: dict[str, Any]) -> FourHandedState:
    """Rebuild the dealt state from :func:`deal_record`.

    Parameters
    ----------
    game : FourHandedEuchre
        The rules.
    deal : dict
        The record's ``deal``.

    Returns
    -------
    FourHandedState
        The state at the start of bidding.
    """
    hands = tuple([parse_card(c) for c in h] for h in deal["hands"])
    return game.state_from_cards(int(deal["dealer"]), hands, parse_card(deal["upcard"]),  # type: ignore[arg-type]
                                 [parse_card(c) for c in deal["kitty"]])  # fmt: skip


def warm_up(game: FourHandedWebGame) -> None:
    """Play one throwaway hand with a hint, so numba compiles before the first visitor.

    Parameters
    ----------
    game : FourHandedWebGame
        A game to use up (it is left finished).
    """
    hinted = False
    while game.state.phase != Phase.DONE:
        moves = game.tracker.legal_moves()
        if not hinted:
            game.hint(10)
            hinted = True
        game.act(moves[0])
