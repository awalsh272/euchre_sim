import http.client
import json
import threading

import pytest

from cardsim.assistant import ScriptedBackend
from cardsim.assistant.backends import Usage, trim_history
from cardsim.games.euchre.two_handed.game import Phase
from cardsim.web.hosting import (
    CoachGuard,
    HostConfig,
    InviteFile,
    Invites,
    SessionStore,
    new_token,
)
from cardsim.web.server import make_server
from cardsim.web.two_handed import WebGame, warm_up

ALICE, BOB = new_token(), new_token()


# ------------------------------------------------------------------ invites
def test_invites_parse_and_check():
    inv = Invites.parse(f"# friends\nalice={ALICE}\n, bob = {BOB}\n")
    assert inv.check_token(ALICE) == "alice" and inv.check_token(BOB) == "bob"
    assert inv.check_token("x" * 22) is None
    cookie = inv.cookie_for("alice")
    assert inv.check_cookie(cookie) == "alice"
    assert inv.check_cookie(cookie[:-1] + ("1" if cookie[-1] == "0" else "0")) is None
    assert inv.check_cookie("bob." + cookie.split(".")[1]) is None
    assert inv.check_cookie(None) is None and inv.check_cookie("garbage") is None


def test_changing_a_token_revokes_the_cookie():
    cookie = Invites({"alice": ALICE}).cookie_for("alice")
    assert Invites({"alice": new_token()}).check_cookie(cookie) is None
    assert Invites({"bob": BOB}).check_cookie(cookie) is None


@pytest.mark.parametrize(
    "text",
    ["alice", f"al ice={ALICE}", "alice=short", f"alice={ALICE},bob={ALICE}", f"a={ALICE},a={BOB}"],
)
def test_invites_reject_bad_entries(text):
    with pytest.raises(ValueError):
        Invites.parse(text)


def test_invites_load(tmp_path, monkeypatch):
    monkeypatch.delenv("CARDSIM_INVITES", raising=False)
    assert Invites.load() is None
    monkeypatch.setenv("CARDSIM_INVITES", f"alice={ALICE}")
    assert Invites.load().check_token(ALICE) == "alice"
    f = tmp_path / "invites.txt"
    f.write_text(f"bob={BOB}\n")
    assert Invites.load(str(f)).check_token(BOB) == "bob"
    f.write_text("# nobody yet\n")
    with pytest.raises(ValueError):
        Invites.load(str(f))


def test_invite_file_add_revoke_and_reload(tmp_path):
    path = tmp_path / "access" / "invites.txt"
    server_view = InviteFile(path)  # what the running server holds
    assert server_view.tokens == {} and server_view.check_token(ALICE) is None
    editor = InviteFile(path)  # what `cardsim invite` uses
    token, new = editor.add("alice")
    assert new and editor.add("alice") == (token, False)
    # The server sees the change without being restarted...
    assert server_view.check_token(token) == "alice"
    cookie = server_view.cookie_for("alice")
    assert server_view.check_cookie(cookie) == "alice"
    editor.add("bob")
    assert editor.names() == ["alice", "bob"]
    assert path.stat().st_mode & 0o077 == 0  # not root here: private to its owner
    # ...and revoking ends both the link and the sign-in at once.
    assert editor.revoke("alice") and not editor.revoke("alice")
    assert server_view.check_token(token) is None and server_view.check_cookie(cookie) is None
    assert server_view.names() == ["bob"]


def test_invite_file_keeps_last_good_list_on_a_bad_edit(tmp_path):
    path = tmp_path / "invites.txt"
    path.write_text(f"alice={ALICE}\n")
    inv = InviteFile(path)
    assert inv.check_token(ALICE) == "alice"
    path.write_text("alice=short\n")
    assert inv.check_token(ALICE) == "alice"
    with pytest.raises(ValueError):
        InviteFile(path).add("bob")
    with pytest.raises(ValueError):
        InviteFile(tmp_path / "other.txt").add("not ok!")


def test_cli_invite_with_a_file(tmp_path, monkeypatch, capsys):
    from cardsim.cli import main

    f = str(tmp_path / "invites.txt")
    monkeypatch.setenv("CARDSIM_URL", "https://example.test/")
    main(["invite", "alice", "--file", f])
    out = capsys.readouterr().out
    assert "invited alice" in out and "https://example.test/join/" in out
    token = out.strip().rsplit("/", 1)[1]
    assert InviteFile(f).check_token(token) == "alice"
    main(["invite", "--list", "--file", f])
    assert capsys.readouterr().out.split() == ["alice"]
    main(["invite", "--revoke", "alice", "--file", f])
    assert "revoked alice" in capsys.readouterr().out
    main(["invite", "--list", "--file", f])
    assert "nobody" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["invite", "--list"])  # no file: nothing to list
    main(["invite", "bob", "--url", "https://x.test"])  # no file: print only
    out = capsys.readouterr().out
    assert out.startswith("bob=") and "https://x.test/join/" in out


def test_gate_follows_the_invite_file(tmp_path):
    path = tmp_path / "invites.txt"
    store = SessionStore(lambda: WebGame(seed=1, samples=10))
    srv = make_server(store, port=0, hosting=HostConfig(invites=InviteFile(path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        token, _ = InviteFile(path).add("alice")
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", f"/join/{token}")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 303 and "cardsim_auth" in (resp.getheader("Set-Cookie") or "")
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


# ----------------------------------------------------------------- sessions
def test_session_store_isolates_expires_and_caps():
    now = [0.0]
    store = SessionStore(
        lambda: WebGame(seed=1), max_sessions=2, idle_seconds=100, clock=lambda: now[0]
    )
    a, ga = store.get(None)
    b, gb = store.get(None)
    assert a != b and ga is not gb
    assert store.get(a) == (a, ga)
    store.get(None)  # over the cap: b, least recently used, goes
    assert len(store) == 2 and store.get(b)[0] != b
    now[0] = 1000.0  # everything idle
    assert store.get(a)[0] != a


# --------------------------------------------------------------------- HTTP
class Client:
    def __init__(self, port):
        self.port, self.cookies = port, {}

    def req(self, method, path, body=None, ctype="application/json", raw=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Cookie": "; ".join(f"{k}={v}" for k, v in self.cookies.items())}
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        if data is not None:
            h["Content-Type"] = ctype
        h.update(headers or {})
        conn.request(method, path, body=data, headers=h)
        r = conn.getresponse()
        for v in r.headers.get_all("Set-Cookie") or []:
            k, _, rest = v.partition("=")
            self.cookies[k] = rest.split(";")[0]
        out = r.status, r.read(), r.headers
        conn.close()
        return out


@pytest.fixture
def hosted():
    store = SessionStore(lambda: WebGame(seed=1, samples=10))
    hosting = HostConfig(
        invites=Invites({"alice": ALICE, "bob": BOB}),
        max_body=4096,
        max_hint_samples=20,
        detailed_errors=False,
    )
    srv = make_server(store, port=0, hosting=hosting)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], store
    srv.shutdown()
    srv.server_close()


def test_gate_blocks_until_invite_opened(hosted):
    port, _ = hosted
    c = Client(port)
    status, page, _ = c.req("GET", "/")
    assert status == 403 and b"invite" in page and b"<h1>Euchre</h1>" in page
    assert c.req("GET", "/api/state")[0] == 401
    assert c.req("POST", "/api/act", {"move": "pass"})[0] == 401
    assert c.req("GET", "/dashboard")[0] == 403
    assert c.req("GET", "/healthz")[:2] == (200, b"ok")
    status, page, _ = c.req("GET", "/join/" + "x" * 22)
    assert status == 403 and b"not valid" in page and "cardsim_auth" not in c.cookies
    status, _, headers = c.req("GET", "/join/" + ALICE)
    assert status == 303 and headers["Location"] == "/"
    assert c.req("GET", "/")[0] == 200
    assert c.req("GET", "/api/state")[0] == 200


def test_cookies_are_httponly_and_secure_off_localhost(hosted):
    port, _ = hosted
    c = Client(port)
    _, _, headers = c.req("GET", "/join/" + ALICE, headers={"Host": "euchre.example"})
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" in cookie
    _, _, headers = Client(port).req("GET", "/join/" + ALICE)
    assert "Secure" not in headers["Set-Cookie"]  # plain http on localhost still works


def test_each_browser_gets_its_own_game(hosted):
    port, store = hosted
    a, b = Client(port), Client(port)
    a.req("GET", "/join/" + ALICE)
    b.req("GET", "/join/" + BOB)
    sa = json.loads(a.req("GET", "/api/state")[1])
    json.loads(b.req("GET", "/api/state")[1])
    assert len(store) == 2 and a.cookies["cardsim_sid"] != b.cookies["cardsim_sid"]
    a.req("POST", "/api/new", {"reset": True})
    a.req("POST", "/api/new", {})
    assert json.loads(a.req("GET", "/api/state")[1])["hand_no"] == sa["hand_no"] + 1
    assert json.loads(b.req("GET", "/api/state")[1])["hand_no"] == sa["hand_no"]
    assert len(store) == 2  # the same browser keeps its game


def test_request_limits(hosted):
    port, _ = hosted
    c = Client(port)
    c.req("GET", "/join/" + ALICE)
    assert c.req("POST", "/api/chat", raw=b"x" * 5000)[0] == 413
    assert c.req("POST", "/api/new", {}, ctype="application/x-www-form-urlencoded")[0] == 415
    assert c.req("POST", "/api/new", {}, ctype="text/plain")[0] == 415
    assert c.req("POST", "/api/new", raw=b"[1]")[0] == 400
    assert c.req("POST", "/api/nope", {})[0] == 404
    status, body, _ = c.req("POST", "/api/hint", {"samples": 5000})
    assert status == 200 and json.loads(body)["advice"]["n_worlds"] == 20
    assert c.req("POST", "/api/hint", {"samples": "lots"})[0] == 400


def test_errors_hide_details_when_hosted(hosted, monkeypatch):
    port, _ = hosted
    c = Client(port)
    c.req("GET", "/join/" + ALICE)

    def boom(self, samples=None):
        raise KeyError("secret internals")

    monkeypatch.setattr(WebGame, "hint", boom)
    status, body, _ = c.req("POST", "/api/hint", {})
    assert status == 500 and b"secret" not in body and b"went wrong" in body


def test_pages_carry_security_headers(hosted):
    port, _ = hosted
    c = Client(port)
    c.req("GET", "/join/" + ALICE)
    _, page, headers = c.req("GET", "/")
    csp = headers["Content-Security-Policy"]
    nonce = csp.split("'nonce-")[1].split("'")[0]
    assert f'<script nonce="{nonce}">'.encode() in page
    assert "frame-ancestors 'none'" in csp and headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"


def test_local_mode_stays_open():
    srv = make_server(WebGame(seed=1, samples=10), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = Client(srv.server_address[1])
        assert c.req("GET", "/")[0] == 200
        assert c.req("POST", "/api/new", {}, ctype="text/plain")[0] == 200
        assert "cardsim_sid" not in c.cookies and "cardsim_auth" not in c.cookies
    finally:
        srv.shutdown()
        srv.server_close()


# -------------------------------------------------------------- coach limits
def test_usage_cost_uses_model_prices():
    u = Usage(input=1_000_000, output=1_000_000, cache_read=1_000_000, cache_write=0)
    assert u.cost("claude-haiku-5-5") == pytest.approx(0.10 + 0.50 + 0.01)
    assert u.cost("some-new-model") == pytest.approx(10 + 50 + 1)  # unknown: priced high
    a = Usage(5, 7, calls=1)
    b = a.copy()
    a.add(Usage(1, 2, calls=1))
    assert a.minus(b) == Usage(1, 2, calls=1)


def test_trim_history_keeps_latest_questions_whole():
    msgs = [{"role": "system", "content": "sys"}]
    for q in "abc":
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "calling"},
            {"role": "user", "content": [{"type": "tool_result"}]},
            {"role": "assistant", "content": f"answer {q}"},
        ]
    trim_history(msgs, 2, start=1)  # room for 1 old question + the new one
    assert msgs[0]["content"] == "sys"
    assert [
        m["content"] for m in msgs if isinstance(m["content"], str) and m["role"] == "user"
    ] == ["c"]
    assert msgs[1] == {"role": "user", "content": "c"}
    trim_history(msgs, 1, start=1)
    assert msgs == [{"role": "system", "content": "sys"}]
    trim_history(msgs, None)


def test_anthropic_backend_trims_history():
    from cardsim.assistant.backends import AnthropicBackend

    b = AnthropicBackend(client=object(), max_history_turns=2)
    for q in "abcd":
        b.add_user(q)
        b.messages.append({"role": "assistant", "content": "ok"})
    assert [m["content"] for m in b.messages if m["role"] == "user"] == ["c", "d"]


def make_guard(tmp_path, now, **kw):
    return CoachGuard(state_path=str(tmp_path / "coach.json"), clock=lambda: now[0], **kw)


def test_guard_budget_quota_rate_and_length(tmp_path):
    now = [1_800_000_000.0]
    g = make_guard(
        tmp_path, now, daily_budget=0.01, per_friend_daily=3, per_friend_per_minute=2, max_chars=20
    )
    assert "too long" in g.admit("alice", "x" * 21)
    assert g.admit("alice", "q1") is None and g.admit("alice", "q2") is None
    assert "wait a minute" in g.admit("alice", "q3")
    assert g.admit("bob", "q1") is None  # per friend
    now[0] += 61
    assert g.admit("alice", "q3") is None
    now[0] += 61
    assert "tomorrow" in g.admit("alice", "q4")  # 3 a day
    assert g.status("alice") == {"enabled": True, "left_today": 0}
    g.charge("bob", 0.02)
    assert "budget" in g.admit("bob", "q2")
    assert g.status("bob") == {"enabled": False, "left_today": 0}


def test_guard_persists_and_resets_daily(tmp_path):
    now = [1_800_000_000.0]
    g = make_guard(tmp_path, now, daily_budget=1.0)
    g.admit("alice", "hi")
    g.charge("alice", 0.25)
    again = make_guard(tmp_path, now, daily_budget=1.0)  # a restart keeps today's numbers
    assert again.spent == pytest.approx(0.25) and again.asked == {"alice": 1}
    now[0] += 86400
    later = make_guard(tmp_path, now, daily_budget=1.0)
    assert later.spent == 0 and later.status("alice")["left_today"] == 30
    assert "switched off" in make_guard(tmp_path, now, enabled=False).admit("alice", "hi")


def test_guard_review_write_ups_spend_budget_not_questions(tmp_path):
    now = [1_800_000_000.0]
    g = make_guard(tmp_path, now, daily_budget=0.01, per_friend_daily=1, per_friend_per_minute=1)
    assert g.admit("alice", "q1") is None
    assert "tomorrow" in g.admit("alice", "q2")
    assert g.admit("alice", "write-up", kind="review") is None  # not a question
    assert g.asked == {"alice": 1}
    g.charge("alice", 0.02)  # but its cost counts
    assert "budget" in g.admit("alice", "write-up", kind="review")
    assert "switched off" in make_guard(tmp_path, now, enabled=False).admit(
        "alice", "w", kind="review"
    )


@pytest.fixture
def coached(tmp_path):
    per_call = Usage(input=1_000_000, output=0, calls=1)  # $0.10 a call on Haiku

    def new_game():
        return WebGame(
            seed=1,
            samples=10,
            lock_effort=True,
            coach_effort="low",
            backend_factory=lambda: ScriptedBackend(
                ["one", "two", "three"], usage_per_call=per_call, model="claude-haiku-5-5"
            ),
        )

    guard = CoachGuard(
        daily_budget=0.15,
        per_friend_daily=5,
        per_friend_per_minute=10,
        state_path=str(tmp_path / "coach.json"),
    )
    hosting = HostConfig(invites=Invites({"alice": ALICE}), coach=guard)
    srv = make_server(SessionStore(new_game), port=0, hosting=hosting)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], guard
    srv.shutdown()
    srv.server_close()


def test_coach_is_capped_over_http(coached):
    port, guard = coached
    c = Client(port)
    c.req("GET", "/join/" + ALICE)
    state = json.loads(c.req("GET", "/api/state")[1])
    assert state["coach"] and state["coach_quota"] == {"enabled": True, "left_today": 5}
    assert state["coach_effort_locked"]
    status, body, _ = c.req("POST", "/api/chat", {"message": "why?", "effort": "max"})
    out = json.loads(body)
    assert status == 200 and out["reply"] == "one" and out["coach_quota"]["left_today"] == 4
    assert guard.spent == pytest.approx(0.10)
    assert json.loads(c.req("GET", "/api/state")[1])["coach_effort"] == "low"  # page ignored
    assert c.req("POST", "/api/chat", {"message": "and?"})[0] == 200
    status, body, _ = c.req("POST", "/api/chat", {"message": "more?"})
    assert status == 429 and b"tomorrow" in body
    assert json.loads(c.req("GET", "/api/state")[1])["coach"] is False
    stored = json.loads((guard.state_path).read_text())
    assert stored["asked"] == {"alice": 2} and stored["spent"] == pytest.approx(0.20)


def test_review_write_up_over_http(coached):
    port, guard = coached
    c = Client(port)
    c.req("GET", "/join/" + ALICE)
    status, body, _ = c.req("POST", "/api/chat", {"message": "x", "kind": "review"})
    assert status == 400 and b"Review game first" in body  # needs a Review game click
    status, body, _ = c.req("POST", "/api/chat", {"message": "x", "kind": "bogus"})
    assert status == 400 and b"unknown chat kind" in body
    for _ in range(40):
        state = json.loads(c.req("GET", "/api/state")[1])
        if state["result"]:
            break
        c.req("POST", "/api/act", {"move": state["legal_moves"][0]})
    assert c.req("POST", "/api/review", {"samples": 10})[0] == 200
    status, body, _ = c.req("POST", "/api/chat", {"message": "x", "kind": "review"})
    out = json.loads(body)
    assert status == 200 and out["coach_quota"]["left_today"] == 5  # not a question
    assert guard.asked == {} and guard.spent == pytest.approx(0.10)  # but it spent
    status, body, _ = c.req("POST", "/api/chat", {"message": "x", "kind": "review"})
    assert status == 400  # one write-up per Review game click


def test_warm_up_plays_a_hand():
    g = WebGame(seed=0, bot="pimc")
    warm_up(g)
    assert g.state.phase == Phase.DONE


def test_hand_log_names_the_invitee(tmp_path):
    from cardsim.analysis.hand_logs import load_hands
    from cardsim.web.hand_log import HandLog

    log = HandLog(tmp_path, names=True)
    store = SessionStore(lambda: WebGame(seed=1, samples=10, hand_log=log),
                         on_drop=lambda g: g.close_hand_log())  # fmt: skip
    srv = make_server(store, port=0, hosting=HostConfig(invites=Invites({"alice": ALICE})))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = Client(srv.server_address[1])
        c.req("GET", "/join/" + ALICE)
        for _ in range(40):
            state = json.loads(c.req("GET", "/api/state")[1])
            if state["result"]:
                break
            c.req("POST", "/api/act", {"move": state["legal_moves"][0]})
        assert state["result"]
        c.req("POST", "/api/new", {})
        c.req(
            "POST",
            "/api/act",
            {"move": json.loads(c.req("GET", "/api/state")[1])["legal_moves"][0]},
        )
    finally:
        srv.shutdown()
        srv.server_close()
    store.close()  # shutdown: the unfinished hand 2 is logged too
    hands = load_hands(tmp_path)
    assert [(h["player"], h["status"], h["hand_no"]) for h in hands] == [
        ("alice", "finished", 1), ("alice", "abandoned", 2)]  # fmt: skip
