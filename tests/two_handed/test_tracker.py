import json

import numpy as np
import pytest

from cardsim.analysis.play import recommend_play
from cardsim.analysis.two_handed.advice import advise, options_table, position_seed
from cardsim.analysis.two_handed.play_features import TRUMP_WEIGHTS, opponent_bid
from cardsim.cli import main
from cardsim.core.agents import RandomAgent
from cardsim.games.euchre.rules import EUCHRE_SPEC as S
from cardsim.games.euchre.rules import trump_tables
from cardsim.games.euchre.two_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS, Phase, TwoHandedEuchre
from cardsim.games.euchre.two_handed.tracker import TableTracker, parse_bid, parse_card

VIEW = {"hand": "JH JD AH 9C", "up": "KH TS QD 9S", "opp_up": "AS KC 9H TD"}


def names(mask):
    return [S.name(c) for c in range(24) if mask >> c & 1]


def tracker_for(game, true, me):
    opp = 1 - me
    return TableTracker.new(
        me,
        true.dealer,
        names(true.hands[me]),
        [S.name(c) for c in true.up[me]],
        [S.name(c) for c in true.up[opp]],
        game=game,
    )


def follow(game, true, t, agent, rng, stop=None):
    """Play the true game and mirror every event into the tracker."""
    while true.phase != Phase.DONE and not (stop and stop(true)):
        a = agent.act(game, true, rng)
        true = game.apply(true, a)
        if a >= CALL_BASE:
            t.bid(a)
        else:
            t.play(S.name(a))
        for q, i in t.pending_reveals():
            t.reveal(q, i, S.name(true.up[q][i]))
    return true


@pytest.mark.parametrize("timing", ["after_trick", "immediate"])
@pytest.mark.parametrize("seed", range(40))
def test_tracker_observation_matches_true_game(timing, seed):
    game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing=timing))
    rng = np.random.default_rng(seed)
    true = game.new_state(rng)
    me = seed % 2
    t = tracker_for(game, true, me)
    agent = RandomAgent() if seed % 3 else HeuristicAgent()
    while true.phase != Phase.DONE:
        steps = len(true.history)
        true = follow(game, true, t, agent, rng, stop=lambda s, k=steps: len(s.history) > k)
        assert game.observation(t.state, me) == game.observation(true, me)
    assert t.state.tricks_won == true.tricks_won
    assert t.summary()["points"] == list(game.returns(true))
    again = TableTracker.from_dict(json.loads(json.dumps(t.to_dict())))
    assert game.observation(again.state, me) == game.observation(true, me)


@pytest.mark.parametrize("seed", range(3))
def test_tracker_state_gives_same_advice_as_true_state(seed):
    game = TwoHandedEuchre()
    rng = np.random.default_rng(seed)
    true = game.new_state(rng)
    agent = HeuristicAgent()
    me = 0
    t = tracker_for(game, true, me)
    true = follow(game, true, t, agent, rng,
                  stop=lambda s: s.phase == Phase.PLAY and s.to_act == me
                  and sum(s.tricks_won) >= 4)  # fmt: skip
    if true.phase == Phase.DONE:
        pytest.skip("hand ended early")
    a = recommend_play(game, true, n_samples=20, seed=1).to_dict()
    b = recommend_play(game, t.state, n_samples=20, seed=1).to_dict()
    assert a["cards"] == b["cards"]


def test_parse_helpers():
    assert parse_card("jh") == S.parse("JH") == parse_card(S.parse("JH"))
    assert parse_card("10S") == S.parse("TS")
    assert parse_bid("pass") == PASS
    assert parse_bid("Hearts") == parse_bid("h") == parse_bid("heart") == CALL_BASE + 2
    for bad in ("XX", 99):
        with pytest.raises(ValueError):
            parse_card(bad)
    with pytest.raises(ValueError):
        parse_bid("no trump")


def test_tracker_rejects_impossible_events():
    t = TableTracker.new(seat=1, dealer=0, **VIEW)
    with pytest.raises(ValueError):
        t.play("JH")  # still bidding
    t.bid("pass")
    with pytest.raises(ValueError):
        t.bid("pass")  # stick the dealer
    t.bid("spades")
    with pytest.raises(ValueError):
        t.bid("hearts")  # bidding over
    t.play("9C")
    with pytest.raises(ValueError):
        t.play("JH")  # our own card: the opponent cannot hold it
    with pytest.raises(ValueError):
        t.reveal(0, 0, "QH")  # nothing turned up
    with pytest.raises(ValueError):
        TableTracker.new(seat=1, dealer=0, hand="JH JD AH 9C", up="JH TS QD 9S",
                         opp_up="AS KC 9H TD")  # fmt: skip


def test_pending_reveal_blocks_play_and_rejects_seen_card():
    t = TableTracker.new(seat=1, dealer=0, **VIEW)
    t.bid("pass")
    t.bid("hearts")
    t.play("KH")  # our face-up card from stack 0 -> its face-down card turns up after the trick
    t.play("9H")  # opponent follows with their face-up trump (stack 2)
    pending = t.pending_reveals()
    assert (1, 0) in pending and (0, 2) in pending
    with pytest.raises(ValueError):
        t.play("JH")
    with pytest.raises(ValueError):
        advise(t)
    with pytest.raises(ValueError):
        t.reveal(1, 0, "AS")  # visible on the opponent's table
    # Ungiven cards must not leak the tracker's placeholder identities.
    s = t.summary()
    assert s["your_table"][0] == "??" and s["opp_table"][2] == "??"
    assert s["legal_moves"] == []
    t.reveal(1, 0, "QH")
    t.reveal(0, 2, "9D")
    assert not t.pending_reveals()
    assert t.summary()["your_table"][0] == "QH"
    assert t.summary()["opp_table"][2] == "9D"


def test_opponent_showing_out_keeps_hand_consistent():
    # The opponent shows no clubs; we lead the 9 of trump (clubs) and they discard.
    t = TableTracker.new(seat=1, dealer=0, hand="JH JD AH 9C", up="KH TS QD 9S",
                         opp_up="AS KS QS 9H")  # fmt: skip
    t.bid("clubs")
    t.play("9C")
    t.play("QH")
    s = t.state
    clubs = trump_tables(s.trump).suit_masks[0]  # includes the left bower JS
    assert s.hands[0] & clubs == 0
    assert s.shown_out[0] & 1


def test_advise_bid_and_play():
    t = TableTracker.new(seat=1, dealer=0, **VIEW)
    a = advise(t, n_samples=8)
    assert a["decision"] == "bid" and set(a["options"]) == {
        "clubs", "diamonds", "hearts", "spades", "pass"}  # fmt: skip
    assert a["ranked"][0] == a["best"] and a["notes"]
    assert "best:" in options_table(a)
    t.bid("pass")
    t.bid("hearts")
    p = advise(t, n_samples=8)
    assert p["decision"] == "play" and set(p["options"]) == set(t.legal_moves())
    t.play("JH")
    with pytest.raises(ValueError):
        advise(t)  # opponent's turn


def test_advise_weights_play_worlds_by_the_bid():
    t = TableTracker.new(seat=1, dealer=0, **VIEW)
    # Bids always use uniform worlds, whatever ``worlds`` says.
    a = advise(t, n_samples=8)
    assert a["worlds"] == "uniform"
    assert a == advise(t, n_samples=8, worlds="uniform")
    t.bid("pass")
    t.bid("hearts")  # the dealer was stuck: weight TRUMP_WEIGHTS["stuck"]
    assert opponent_bid(t.state, t.seat) == "stuck"
    seed = position_seed(t)

    def evs(rec):
        return {name: m["ev"]["mean"] for name, m in rec.to_dict()["cards"].items()}

    def advised(a):
        return {name: o["ev"] for name, o in a["options"].items()}

    p = advise(t, n_samples=30)
    assert p["worlds"] == "bid" and any("how they bid" in n for n in p["notes"])
    weighted = recommend_play(t.game, t.state, n_samples=30, seed=seed,
                              trump_weight=TRUMP_WEIGHTS["stuck"])  # fmt: skip
    assert advised(p) == pytest.approx(evs(weighted), abs=1e-4)
    u = advise(t, n_samples=30, worlds="uniform")
    assert u["worlds"] == "uniform"
    plain = recommend_play(t.game, t.state, n_samples=30, seed=seed)
    assert advised(u) == pytest.approx(evs(plain), abs=1e-4)
    with pytest.raises(ValueError):
        advise(t, worlds="bad")


def test_advise_seed_follows_the_position():
    t = TableTracker.new(seat=1, dealer=0, **VIEW)
    replayed = TableTracker.from_dict(t.to_dict())
    assert position_seed(t) == position_seed(replayed)
    assert advise(t, n_samples=8) == advise(replayed, n_samples=8)
    before = position_seed(t)
    t.bid("pass")
    assert position_seed(t) != before


def run(capsys, *argv):
    main(list(argv))
    return json.loads(capsys.readouterr().out)


def test_cli_table_and_advise(capsys, tmp_path):
    f = str(tmp_path / "t.json")
    out = run(capsys, "table", "new", "--table", f, "--seat", "1", "--dealer", "0",
              "--hand", VIEW["hand"], "--up", VIEW["up"], "--opp-up", VIEW["opp_up"],
              "--json")  # fmt: skip
    assert out["phase"] == "bid_non_dealer" and out["to_act"] == "you"
    run(capsys, "table", "bid", "pass", "--table", f, "--json")
    out = run(capsys, "table", "bid", "hearts", "--table", f, "--json")
    assert out["trump"] == "hearts" and out["caller"] == 0
    a = run(capsys, "advise", "--table", f, "--samples", "5", "--json")
    assert a["decision"] == "play" and a["worlds"] == "bid"
    a = run(capsys, "advise", "--table", f, "--samples", "5", "--worlds", "uniform", "--json")
    assert a["worlds"] == "uniform"
    out = run(capsys, "table", "play", "KH", "--table", f, "--json")
    out = run(capsys, "table", "play", "9H", "--table", f, "--json")
    assert {(r["seat"], r["stack"]) for r in out["pending_reveals"]} == {(1, 0), (0, 2)}
    run(capsys, "table", "reveal", "QH", "--seat", "1", "--stack", "0", "--table", f, "--json")
    out = run(capsys, "table", "show", "--table", f, "--json")
    assert out["pending_reveals"] == [{"seat": 0, "stack": 2}]
    with pytest.raises(SystemExit):
        main(["table", "play", "XX", "--table", f])
    with pytest.raises(SystemExit):
        main(["table", "new", "--table", f, "--seat", "1", "--hand", "JH", "--up", "x",
              "--opp-up", "y"])  # fmt: skip
    main(["table", "show", "--table", f])
    assert "waiting for" in capsys.readouterr().out


def _random_hands(seed: int, hands: int) -> None:
    from cardsim.web.two_handed import WebGame

    rng = np.random.default_rng(seed)
    g = WebGame(seed=seed, samples=10, bot="heuristic")
    for hand in range(hands):
        if hand:
            g.new_hand()
        while not g._is_done(g.state):
            g.act(str(rng.choice(g.tracker.legal_moves())))
            t, s, me = g.tracker.state, g.state, g.human
            assert t.hands[me] == s.hands[me] and t.up == s.up  # the view always agrees
            assert bin(t.hands[1 - me]).count("1") == bin(s.hands[1 - me]).count("1")


@pytest.mark.parametrize(("seed", "hands"), [(69, 1), (140, 4), (151, 1)])
def test_two_stacks_turning_up_at_once_keep_a_consistent_deal(seed: int, hands: int) -> None:
    # Both stacks flip when a trick ends. Re-dealing the hidden cards after the first
    # reveal could find no deal that fits ("no deal of the hidden cards fits what has
    # been seen") while the card the opponent must hold was still under the other
    # stack; these seeds hit that in about 3 hands in 1,000 of random play.
    _random_hands(seed, hands)


def test_random_play_never_loses_the_deal() -> None:
    for seed in range(200):
        _random_hands(seed, 5)
