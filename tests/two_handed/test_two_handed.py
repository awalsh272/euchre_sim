import numpy as np
import pytest

from cardsim.core.agents import RandomAgent
from cardsim.core.cards import iter_bits, popcount
from cardsim.core.config import load_game
from cardsim.core.simulate import run_many
from cardsim.games.euchre.rules import EUCHRE_SPEC as S
from cardsim.games.euchre.two_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS, Phase, TwoHandedEuchre

HEARTS = 2


def c(name):
    return S.parse(name)


def fixed_state(game, dealer=0):
    # P0 hand / up / down, P1 hand / up / down
    names = [
        ["JH", "JD", "AH", "KH"],
        ["9C", "TC", "JC", "QC"],
        ["KC", "AC", "9S", "TS"],
        ["9D", "TD", "QD", "KD"],
        ["AD", "9H", "TH", "QH"],
        ["JS", "QS", "KS", "AS"],
    ]
    h0, u0, d0, h1, u1, d1 = ([c(n) for n in grp] for grp in names)
    return game.state_from_cards(dealer, (h0, h1), (u0, u1), (d0, d1))


def test_deal_layout():
    game = TwoHandedEuchre()
    st = game.new_state(np.random.default_rng(0))
    for p in (0, 1):
        assert popcount(st.hands[p]) == 4
        assert popcount(st.up_mask(p)) == 4
        assert popcount(st.down_mask(p)) == 4
    allc = st.hands[0] | st.hands[1]
    for p in (0, 1):
        allc |= st.up_mask(p) | st.down_mask(p)
    assert allc == S.full_mask


def test_stick_the_dealer():
    game = TwoHandedEuchre()
    st = fixed_state(game, dealer=0)
    assert game.current_player(st) == 1
    st = game.apply(st, PASS)
    assert st.phase == Phase.BID_DEALER and st.to_act == 0
    assert PASS not in game.legal_actions(st)
    loose = TwoHandedEuchre(TwoHandedEuchreConfig(stick_the_dealer=False))
    st2 = loose.apply(loose.apply(fixed_state(loose), PASS), PASS)
    assert loose.is_terminal(st2) and loose.returns(st2) == (0.0, 0.0)


def test_non_dealer_leads_even_if_dealer_calls():
    game = TwoHandedEuchre()
    st = game.apply(game.apply(fixed_state(game, dealer=0), PASS), CALL_BASE + HEARTS)
    assert st.caller == 0 and st.to_act == 1


def test_flip_after_trick_hides_card_until_trick_ends():
    game = TwoHandedEuchre()
    st = game.apply(fixed_state(game, dealer=0), CALL_BASE + HEARTS)  # P1 calls, P1 leads
    st = game.apply(st, c("AD"))  # P1 leads face-up AD; JS underneath stays hidden
    assert c("JS") not in game.legal_actions(st)
    assert st.up[1][0] == -1 and st.down[1][0] == c("JS")
    obs = game.observation(st, 0)
    assert obs.hidden_down[1][0]
    st = game.apply(st, game.legal_actions(st)[0])
    assert st.up[1][0] == c("JS") and st.down[1][0] == -1


def test_immediate_flip():
    game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing="immediate"))
    st = game.apply(fixed_state(game, dealer=0), CALL_BASE + HEARTS)
    st = game.apply(st, c("AD"))
    assert st.up[1][0] == c("JS")


def test_must_follow_suit_with_left_bower():
    game = TwoHandedEuchre()
    st = game.apply(fixed_state(game, dealer=0), CALL_BASE + HEARTS)
    st = game.apply(st, c("TD"))  # P1 leads TD (hand); P0 has no plain diamonds visible
    legal = set(game.legal_actions(st))
    # P0 holds JD (trump now) but no plain diamonds -> may play anything
    assert c("JD") in legal and c("9C") in legal


@pytest.mark.parametrize("seed", range(20))
def test_random_play_invariants(seed):
    game = TwoHandedEuchre()
    rng = np.random.default_rng(seed)
    st = game.new_state(rng)
    agent = RandomAgent()
    while not game.is_terminal(st):
        st = game.apply(st, agent.act(game, st, rng))
    assert sum(st.tricks_won) == 12
    assert st.played == S.full_mask
    pts = game.returns(st)
    assert max(pts) > 0 and min(pts) == 0


@pytest.mark.parametrize("seed", range(10))
def test_determinize_consistent(seed):
    game = TwoHandedEuchre()
    rng = np.random.default_rng(seed)
    st = game.new_state(rng)
    agent = RandomAgent()
    for _ in range(int(rng.integers(0, 14))):
        st = game.apply(st, agent.act(game, st, rng))
    p = int(rng.integers(2))
    for _ in range(20):
        w = game.determinize(st, p, rng)
        assert game.observation(w, p) == game.observation(st, p)
        assert w.played == st.played
        # opponent hand respects shown-out suits
        if w.trump >= 0:
            from cardsim.games.euchre.rules import trump_tables

            t = trump_tables(w.trump)
            for s in range(4):
                if st.shown_out[1 - p] >> s & 1:
                    assert w.hands[1 - p] & t.suit_masks[s] == 0
        cards = w.hands[0] | w.hands[1] | w.played
        for q in (0, 1):
            cards |= w.up_mask(q) | w.down_mask(q)
        assert cards == S.full_mask


def test_enumerate_matches_count_late_in_hand():
    game = TwoHandedEuchre()
    rng = np.random.default_rng(3)
    st = game.new_state(rng)
    agent = HeuristicAgent()
    while sum(st.tricks_won) < 8 and not game.is_terminal(st):
        st = game.apply(st, agent.act(game, st, rng))
    worlds = list(game.enumerate_worlds(st, 0))
    assert len(worlds) == game.count_worlds(st, 0)
    assert len({(w.hands, w.down) for w in worlds}) == len(worlds)


def test_simulate_from_config():
    game = load_game("configs/two_handed_euchre.toml")
    results = run_many(game, [HeuristicAgent(), HeuristicAgent()], n=50, seed=1)
    assert len(results) == 50
    assert all(r.to_dict()["caller_tricks"] >= 0 for r in results)
    assert list(iter_bits(0)) == []
