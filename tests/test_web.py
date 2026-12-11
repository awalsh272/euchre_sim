import json
import re
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser
from importlib import resources

import pytest

from cardsim.assistant import ScriptedBackend
from cardsim.assistant.two_handed.tools import get_advice, review_bid
from cardsim.games.euchre import TwoHandedEuchre
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import Phase
from cardsim.games.euchre.two_handed.tracker import parse_card
from cardsim.web.server import make_server
from cardsim.web.two_handed import WebGame


@pytest.mark.parametrize("timing", ["after_trick", "immediate"])
@pytest.mark.parametrize("seed", range(4))
def test_full_match_keeps_view_consistent(seed, timing):
    game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing=timing))
    g = WebGame(game, seed=seed, human=seed % 2)
    hands = 0
    while not g.match_over:
        v = g.view()
        if v["phase"] == "done":
            assert v["result"] is not None
            g.new_hand()
            hands += 1
            continue
        assert v["to_act"] == "you" and v["legal_moves"]
        assert game.observation(g.tracker.state, g.human) == game.observation(g.state, g.human)
        g.act(v["legal_moves"][-1])
    assert max(g.scores) >= game.config.target_score and hands >= 4
    assert "match" in g.log[-1]
    g.new_hand()  # a finished match starts a new one
    assert g.scores == [0.0, 0.0] and g.hand_no == 1


def test_act_rejects_illegal_moves_and_dealer_alternates():
    g = WebGame(seed=5)
    with pytest.raises(ValueError):
        g.act("XX")
    d0 = g.dealer
    while g.state.phase != Phase.DONE:
        g.act(g.view()["legal_moves"][0])
    with pytest.raises(ValueError):
        g.act("pass")
    g.new_hand()
    assert g.dealer == 1 - d0
    g.new_hand(reset=True)
    assert g.hand_no == 1


def test_hint_and_chat():
    g = WebGame(seed=2, samples=10)
    a = g.hint()
    assert a["decision"] == "bid" and a["best"] in g.view()["legal_moves"]
    with pytest.raises(RuntimeError):
        g.chat("hi")  # coach off
    script = ScriptedBackend([[("show_table", {}), ("get_advice", {"samples": 10})], "Call it."])
    g = WebGame(seed=2, samples=10, backend_factory=lambda: script)
    out = g.chat("what now?")
    assert out["reply"] == "Call it."
    assert [t["name"] for t in out["tools"]] == ["show_table", "get_advice"]
    assert all(t["ok"] for t in out["tools"])
    assert "record_bid" not in {t["name"] for t in script.tools}  # read-only coach

    def broken():
        raise RuntimeError("no key")

    g = WebGame(seed=2, backend_factory=broken)
    with pytest.raises(RuntimeError, match="cannot start the coach"):
        g.chat("hi")
    assert g.view()["coach_error"] == "no key"


def test_coach_gives_the_hints_figures():
    # The hint and the coach analyze the same decision with the same worlds, so their
    # figures match exactly; before, they used different seeds and could disagree.
    script = ScriptedBackend([[("get_advice", {"samples": 40})], "Done.", "Again."])
    g = WebGame(seed=2, samples=10, backend_factory=lambda: script)
    g.chat("what now?", samples=30)
    assert g.session.samples == 30
    hint = g.hint(30)
    coach = get_advice(g.session, samples=500)  # the model's own number is ignored
    assert coach["n_worlds"] == hint["n_worlds"] == 30
    assert coach["options"] == hint["options"] and coach["best"] == hint["best"]
    # A look back at the bid sees the same worlds as the hint did at the time.
    g.act(hint["best"])
    review = review_bid(g.session)
    assert review["options"] == hint["options"]
    # The world cap applies to the coach too.
    g.session.max_samples = 20
    g.chat("again?", samples=500)
    assert g.session.samples == 20


def test_clear_chat_forgets_the_conversation():
    g = WebGame(seed=2, samples=10)
    g.clear_chat()  # coach off or not started yet: nothing to clear
    script = ScriptedBackend(["one", "two"])
    g = WebGame(seed=2, samples=10, backend_factory=lambda: script)
    g.chat("hi")
    assert script.transcript
    hand = g.view()
    g.clear_chat()
    assert script.transcript == [] and script.system  # fresh conversation, same prompt
    assert g.view() == hand  # the hand is untouched
    assert g.chat("again")["reply"] == "two"


@pytest.fixture
def server():
    script = ScriptedBackend(["Hello from the coach."])
    srv = make_server(WebGame(seed=1, samples=10, backend_factory=lambda: script), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_api(server):
    status, page = call(server + "/")
    assert status == 200 and b"Two-handed euchre" in page
    status, body = call(server + "/api/state")
    state = json.loads(body)
    assert status == 200 and state["to_act"] == "you" and state["coach"] is True
    status, body = call(server + "/api/act", {"move": state["legal_moves"][0]})
    assert status == 200 and json.loads(body)["state"]["hand_no"] == 1
    status, body = call(server + "/api/act", {"move": "nope"})
    assert status == 400 and "not legal" in json.loads(body)["error"]
    status, body = call(server + "/api/chat", {"message": "hi"})
    assert json.loads(body)["reply"] == "Hello from the coach."
    status, body = call(server + "/api/chat/clear", {})
    assert status == 200 and json.loads(body)["state"]["coach"] is True
    status, body = call(server + "/api/new", {"reset": True})
    assert json.loads(body)["state"]["scores"] == {"you": 0.0, "bot": 0.0}
    status, body = call(server + "/api/hint", {"samples": 10})
    assert status == 200 and "advice" in json.loads(body)
    assert call(server + "/api/nope")[0] == 404
    assert call(server + "/api/nope", {})[0] == 404
    req = urllib.request.Request(server + "/api/act", data=b"[1]", method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 400


def test_practice_setup_deal():
    g = WebGame(seed=4)
    real = g.state
    d0, scores = g.dealer, list(g.scores)
    setup = {"hand": ["JH", "JD", "AH"], "up": "KH QH TH 9H", "opp_up": ["AS"], "dealer": "bot"}
    g.new_hand(setup=setup)
    v = g.view()
    assert v["practice"] and v["setup"] == setup
    assert {"JH", "JD", "AH"} <= set(v["your_hand"]) and len(v["your_hand"]) == 4
    assert [lab.split("/")[0] for lab in v["your_table"]] == ["KH", "QH", "TH", "9H"]
    assert v["opp_table"][0].split("/")[0] == "AS"
    assert g.state.dealer == g.bot_seat and g.state.to_act == g.human
    while g.state.phase != Phase.DONE:
        g.act(g.view()["legal_moves"][0])
    assert g.scores == scores and "not scored" in g.log[0]
    g.new_hand()  # the paused match hand comes back untouched
    assert g.state is real and not g.practice and g.dealer == d0
    assert g.log[-1] == "Back to the match."


def test_practice_setup_rejects_bad_cards():
    g = WebGame(seed=4)
    for bad in (
        {"hand": ["JH", "JH"]},
        {"hand": "9C TC JC QC KC"},
        {"up": ["ZZ"]},
        {"dealer": "nobody"},
    ):
        with pytest.raises(ValueError):
            g.new_hand(setup=bad)
    assert not g.practice  # a rejected setup leaves the match alone
    g.new_hand(setup={"opp_hand": ["JH", "JD", "AH", "KH"], "dealer": "bot"})
    assert g.state.hands[g.bot_seat] == sum(1 << parse_card(c) for c in ("JH", "JD", "AH", "KH"))
    g.new_hand(setup={"dealer": "you"})  # the bot bids first, then it is our turn
    assert g.state.dealer == g.human and g.state.to_act == g.human


def test_pages_share_one_app(tmp_path):
    srv = make_server(WebGame(seed=1, results_dir=str(tmp_path)), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        for path in ("/", "/setup"):
            status, page = call(url + path)
            assert status == 200 and b'class="appnav"' in page and b'id="setupview"' in page
        status, page = call(url + "/dashboard")
        assert status == 200 and b"Bidding studies" in page and b'class="appnav"' in page
        assert b'href="/dashboard" class="active"' in page
        status, page = call(url + "/faq")
        assert status == 200 and b'class="appnav"' in page and b'id="pass-pmake"' in page
        assert b'href="/faq" class="active"' in page and b"data-spa" not in page
        status, body = call(url + "/api/new", {"setup": "JH"})
        assert status == 400 and "object" in json.loads(body)["error"]
        status, body = call(url + "/api/new", {"setup": {"hand": ["JH", "JH"]}})
        assert status == 400 and "twice" in json.loads(body)["error"]
        status, body = call(url + "/api/new", {"setup": {"hand": ["JH"], "dealer": "bot"}})
        state = json.loads(body)["state"]
        assert state["practice"] and "JH" in state["your_hand"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_undo_rewinds_moves_and_score():
    g = WebGame(seed=3)
    with pytest.raises(ValueError, match="nothing to undo"):
        g.undo()
    first = g.view()
    moves = []
    while g.state.phase != Phase.DONE:
        v = g.view()
        assert v["log"][v["undo_points"][-1]["log_index"]].startswith("You") if moves else True
        moves.append(v)
        g.act(v["legal_moves"][-1])
    done = g.view()
    assert len(done["undo_points"]) == len(moves) and sum(g.scores) > 0
    g.undo()  # the last move, after the hand ended: its points come off
    assert g.scores == [0.0, 0.0] and g.result is None
    assert g.view()["your_hand"] == moves[-1]["your_hand"]
    g.act(moves[-1]["legal_moves"][-1])  # replaying gives the same hand (the bot is deterministic)
    assert g.view()["log"] == done["log"] and g.scores == [
        done["scores"]["you"], done["scores"]["bot"]]  # fmt: skip
    g.undo(0)  # back to the first decision
    v = g.view()
    assert v == {**first, "undo_points": []} and not g.history
    assert game_matches_tracker(g)
    with pytest.raises(ValueError, match="nothing to undo"):
        g.undo()
    g.act(v["legal_moves"][0])
    with pytest.raises(ValueError, match="out of range"):
        g.undo(5)
    g.new_hand()
    assert g.view()["undo_points"] == []  # a new deal starts a fresh history


def game_matches_tracker(g):
    return g.game.observation(g.tracker.state, g.human) == g.game.observation(g.state, g.human)


def test_undo_survives_a_practice_detour(server):
    status, body = call(server + "/api/undo", {})
    assert status == 400 and "nothing to undo" in json.loads(body)["error"]
    state = json.loads(call(server + "/api/state")[1])
    state = json.loads(call(server + "/api/act", {"move": state["legal_moves"][0]})[1])["state"]
    marks = state["undo_points"]
    assert len(marks) == 1
    practice = json.loads(call(server + "/api/new", {"setup": {"dealer": "bot"}})[1])["state"]
    assert practice["undo_points"] == []
    back = json.loads(call(server + "/api/new", {})[1])["state"]
    assert back["undo_points"] == marks
    status, body = call(server + "/api/undo", {"to": 0})
    assert status == 200 and json.loads(body)["state"]["undo_points"] == []


def test_coach_effort_setting():
    class Fake(ScriptedBackend):
        effort = "low"

    script = Fake(["one", "two"])
    g = WebGame(seed=2, samples=10, backend_factory=lambda: script, coach_effort="medium")
    assert g.view()["coach_effort"] == "medium"
    g.chat("hi")
    assert script.effort == "medium"
    g.chat("again", effort="high")
    assert script.effort == "high" and g.view()["coach_effort"] == "high"
    with pytest.raises(ValueError):
        g.chat("x", effort="extreme")
    with pytest.raises(ValueError):
        WebGame(coach_effort="extreme")


def test_pimc_opponent_plays_a_hand():
    from cardsim.games.euchre.two_handed.agents import PIMCAgent

    g = WebGame(seed=6, bot="pimc")
    assert isinstance(g.bot, PIMCAgent) and g.view()["bot"] == "pimc"
    while g.state.phase != Phase.DONE:
        g.act(g.view()["legal_moves"][0])
    assert g.result is not None
    g.set_bot("heuristic")
    assert g.view()["bot"] == "heuristic"
    assert set(g.view()["bots"]) == {"pimc", "rules", "heuristic"}
    with pytest.raises(ValueError):
        g.set_bot("oracle")


def test_bot_switch_over_http(server):
    status, body = call(server + "/api/bot", {"bot": "pimc"})
    assert status == 200 and json.loads(body)["state"]["bot"] == "pimc"
    status, body = call(server + "/api/bot", {"bot": "nope"})
    assert status == 400 and "unknown bot" in json.loads(body)["error"]


def test_dashboard_page_is_cached_on_disk(tmp_path, monkeypatch):
    from cardsim.web import server

    run = tmp_path / "r1"
    run.mkdir()
    (run / "manifest.json").write_text("{}")
    calls = []

    def fake_data(results_dir, **kw):
        calls.append(results_dir)
        return {}

    monkeypatch.setattr(server, "dashboard_data", fake_data)
    monkeypatch.setattr(server, "render_html", lambda data, nav: f"page {len(calls)}")
    assert server._Dashboard(str(tmp_path)).page() == b"page 1"
    assert (tmp_path / ".dashboard-cache" / "page.html").read_bytes() == b"page 1"
    # A restarted server serves the saved page without rebuilding it...
    assert server._Dashboard(str(tmp_path)).page() == b"page 1" and len(calls) == 1
    # ...until a run is added or changed.
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "manifest.json").write_text("{}")
    assert server._Dashboard(str(tmp_path)).page() == b"page 2"


def test_dashboard_without_writable_folder_still_serves(tmp_path, monkeypatch):
    from cardsim.web import server

    monkeypatch.setattr(server, "dashboard_data", lambda d, **kw: {})
    monkeypatch.setattr(server, "render_html", lambda data, nav: "page")
    (tmp_path / ".dashboard-cache").write_text("not a folder")
    assert server._Dashboard(str(tmp_path)).page() == b"page"


def test_variant_games_keep_both_matches():
    from cardsim.web.four_handed import FourHandedWebGame
    from cardsim.web.variants import VariantGames

    built = []

    def two():
        built.append("two")
        return WebGame(seed=1, samples=10)

    def four():
        built.append("four")
        return FourHandedWebGame(seed=1, samples=10, bot="heuristic")

    vg = VariantGames({"two_handed": two, "four_handed": four})
    assert built == ["two"] and vg.view()["variant"] == "two_handed"
    assert vg.view()["variants"] == {"two_handed": "Two-handed euchre",
                                     "four_handed": "Four-handed euchre"}  # fmt: skip
    vg.act(vg.view()["legal_moves"][0])
    log2 = vg.view()["log"]
    vg.set_variant("four_handed")
    assert built == ["two", "four"] and vg.view()["variant"] == "four_handed"
    assert vg.view()["scores"] == {"us": 0.0, "them": 0.0}
    vg.act(vg.view()["legal_moves"][-1])
    vg.set_variant("two_handed")
    assert vg.view()["log"] == log2 and built == ["two", "four"]
    vg.session.max_samples = 50  # delegated to the current game
    assert vg.current.session.max_samples == 50
    with pytest.raises(ValueError):
        vg.set_variant("six_handed")


def test_http_variant_switch():
    from cardsim.web.four_handed import FourHandedWebGame
    from cardsim.web.variants import VariantGames

    vg = VariantGames({"two_handed": lambda: WebGame(seed=1, samples=10),
                       "four_handed": lambda: FourHandedWebGame(seed=2, samples=10,
                                                                bot="heuristic")})  # fmt: skip
    srv = make_server(vg, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        state = json.loads(call(url + "/api/state")[1])
        assert state["variant"] == "two_handed" and len(state["variants"]) == 2
        assert b'<body data-variant="two_handed"' in call(url + "/faq")[1]
        status, body = call(url + "/api/variant", {"variant": "four_handed"})
        state = json.loads(body)["state"]
        assert status == 200 and state["variant"] == "four_handed" and state["coach"] is False
        status, page = call(url + "/faq")  # the FAQ opens on the game being played
        assert status == 200 and b'<body data-variant="four_handed"' in page
        status, body = call(url + "/api/hint", {"samples": 10})
        assert status == 200 and json.loads(body)["advice"]["decision"] == "bid"
        status, body = call(url + "/api/act", {"move": state["legal_moves"][0]})
        assert status == 200
        status, body = call(url + "/api/chat", {"message": "hi"})
        assert status == 400 and "coach is off" in json.loads(body)["error"]  # no --backend
        assert call(url + "/api/variant", {"variant": "nope"})[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()
    srv = make_server(WebGame(seed=1), port=0)  # a plain game has one variant
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        assert call(url + "/api/variant", {"variant": "four_handed"})[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()


class _FaqIds(HTMLParser):
    """Collect a page's ids, in-page links and the game (``data-v``) each id belongs to."""

    def __init__(self):
        super().__init__()
        self.stack, self.ids, self.links, self.variants = [], {}, set(), set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        inherited = self.stack[-1] if self.stack else None
        v = a.get("data-v", inherited)
        if "data-v" in a:
            self.variants.add(a["data-v"])
        if "id" in a:
            assert a["id"] not in self.ids, f"duplicate id {a['id']}"
            self.ids[a["id"]] = v
        if (a.get("href") or "").startswith("#"):
            self.links.add(a["href"][1:])
        if tag not in VOID_TAGS:
            self.stack.append(v)

    def handle_endtag(self, tag):
        if tag not in VOID_TAGS and self.stack:
            self.stack.pop()


VOID_TAGS = {"meta", "br", "img", "input", "hr", "link"}

# Anchors from before the FAQ served both games: links and bookmarks still use them.
OLD_FAQ_ANCHORS = str.split(
    "rules four app terms puzzles method limits studies deal ranking bidding play scoring "
    "four-table four-rules four-scoring four-cfr four-hint four-coach board opponents hint "
    "coach undo setup dashboard ev pmake se worlds count stuck strongdealer times-in cost "
    "boss covered void pimc pass-pmake breakeven ev-over-1 pass-positive count-vs-hint "
    "count-ex tie best-lost ask-again close two-pass stuck-negative play-ev m-worlds m-dd "
    "m-avg m-pass s-bid s-play"
)


def test_faq_anchors_and_variants():
    static = resources.files("cardsim.web").joinpath("static")
    p = _FaqIds()
    p.feed(static.joinpath("faq.html").read_text("utf-8"))
    assert p.variants == {"two", "four"}
    assert not set(OLD_FAQ_ANCHORS) - set(p.ids), "an old FAQ anchor went missing"
    assert not p.links - set(p.ids), "an in-page FAQ link points nowhere"
    # The game page's FAQ links (static ones and faqLink("...") calls) all land.
    game = static.joinpath("index.html").read_text("utf-8")
    used = set(re.findall(r'/faq[^"#\s]*#([\w-]+)', game))
    used |= {
        a for pair in re.findall(r'faqLink\(IS4\(\) \? "([\w-]+)" : "([\w-]+)"', game) for a in pair
    }
    used |= set(re.findall(r'faqLink\("([\w-]+)"', game))
    assert {"hint", "four-hint", "four-cfr", "pass-pmake", "four-pass-pmake", "review"} <= used
    assert not used - set(p.ids), f"game page links to missing FAQ anchors {used - set(p.ids)}"
    # Four-handed links open the four-handed answers (the page follows an anchor's game).
    four_only = ("four", "four-hint-bids", "four-cfr", "four-pass-pmake", "four-coach")
    for anchor in (*four_only, "four-count"):
        assert p.ids[anchor] == "four", anchor
    for anchor in ("pass-pmake", "deal", "count", "strongdealer", "s-bid"):
        assert p.ids[anchor] == "two", anchor
    for anchor in ("hint", "four-hint", "coach", "review", "ranking", "undo", "ev", "rules"):
        assert p.ids[anchor] is None, f"{anchor} is shared by both games"


def test_faq_page_variant_default():
    from cardsim.web.server import NAV, _dashboard_nav, _faq_page

    assert b'<body data-variant="two_handed"' in _faq_page()
    page = _faq_page(NAV, "four_handed")
    assert b'<body data-variant="four_handed" class="mixed">' in page
    assert b'href="/faq" class="active"' in page and b"<!--NAV-->" not in page
    assert 'href="/faq?variant=four_handed"' in _dashboard_nav("four_handed")
