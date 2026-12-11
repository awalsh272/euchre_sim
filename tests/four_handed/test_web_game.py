import pytest

from cardsim.games.euchre.four_handed.game import Phase
from cardsim.web.four_handed import FourHandedWebGame


@pytest.mark.parametrize("seed", range(3))
def test_full_match_keeps_view_consistent(seed):
    g = FourHandedWebGame(seed=seed, bot="heuristic")
    game, hands = g.game, 0
    while not g.match_over:
        v = g.view()
        if v["phase"] == "done":
            assert v["result"] is not None
            g.new_hand()
            hands += 1
            continue
        assert v["to_act"] == "you" and v["legal_moves"]
        assert game.observation(g.tracker.state, 0) == game.observation(g.state, 0)
        g.act(v["legal_moves"][(seed + hands) % len(v["legal_moves"])])
    assert max(g.scores) >= 10 and hands >= 2
    assert "wins the match" in g.log[-1]
    g.new_hand()
    assert g.scores == [0.0, 0.0] and g.hand_no == 1


def test_dealer_rotates_and_bad_moves_fail():
    g = FourHandedWebGame(seed=5, bot="heuristic")
    with pytest.raises(ValueError):
        g.act("XX")
    d0 = g.dealer
    g.new_hand()
    assert g.dealer == (d0 + 1) % 4
    assert g.view()["scores"] == {"us": 0.0, "them": 0.0}
    with pytest.raises(ValueError):
        g.set_bot("rules")
    assert FourHandedWebGame(seed=1, bot="rules").bot_name == "pimc"  # falls back


def test_practice_alone_hint_review_and_undo():
    g = FourHandedWebGame(seed=3, samples=20, bot="heuristic")
    g.new_hand(setup={"hand": "JH JD AH KH QH", "upcard": "9H", "dealer": "right"})
    v = g.view()
    assert v["practice"] and v["dealer"] == "right" and v["to_act"] == "you"
    assert v["your_hand"] == ["JD", "JH", "QH", "KH", "AH"] and v["upcard"] == "9H"
    a = g.hint()
    assert a["decision"] == "bid" and a["best"] in v["legal_moves"]
    g.act("order up alone")
    v = g.view()
    assert v["sitting_out"] == "partner" and v["alone"] and v["maker"] == "you"
    assert "sits this hand out" in " ".join(g.log)
    while g.state.phase != Phase.DONE:
        g.act(g.tracker.legal_moves()[0])
    assert g.result["points"]["us"] == 4  # five top trumps march alone
    assert g.scores == [0.0, 0.0]  # practice is not scored
    lt = g.view()["last_trick"]
    assert len(lt["cards"]) == 3 and lt["our_side"]
    r = g.review(20)
    assert r["result"]["you_won"] and r["decisions"][0]["kind"] == "bid"
    g.undo(0)
    assert g.view()["phase"] == "bid_round1" and not g.history
    with pytest.raises(ValueError):
        g.new_hand(setup={"hand": "JH JH"})
    with pytest.raises(ValueError):
        g.new_hand(setup={"upcard": "9H TH"})
    with pytest.raises(RuntimeError):
        g.chat("hi")


def test_dealer_discards():
    g = FourHandedWebGame(seed=0, samples=10, bot="heuristic")
    g.new_hand(setup={"hand": "JH JD AH KH 9C", "upcard": "QH", "dealer": "you",
                      "left": "9S TS QS KS AS", "partner": "9D TD QD KD AD",
                      "right": "9C TC QC KC AC".replace("9C", "JS")})  # fmt: skip
    v = g.view()
    assert v["phase"] == "bid_round1" and v["to_act"] == "you"  # the others passed
    g.act("order up")
    v = g.view()
    assert v["phase"] == "discard" and "QH" not in v["legal_moves"]
    assert g.hint()["decision"] == "discard"
    g.act("9C")
    assert g.view()["your_discard"] == "9C" and g.view()["phase"] == "play"
