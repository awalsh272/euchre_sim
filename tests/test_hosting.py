import http.client
import json
import threading

import pytest

from cardsim.web.hosting import HostConfig, Invites, SessionStore, new_token
from cardsim.web.server import WebGame, make_server

ALICE, BOB = new_token(), new_token()


# ------------------------------------------------------------------ invites
def test_invites_parse_and_check():
    inv = Invites.parse(f"# friends\nalice={ALICE}\n, bob = {BOB}\n")
    assert inv.check_token(ALICE) == "alice" and inv.check_token(BOB) == "bob"
    assert inv.check_token("x" * 22) is None
    cookie = inv.cookie_for("alice")
    assert inv.check_cookie(cookie) == "alice"
    assert inv.check_cookie(cookie[:-1] + "0") is None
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
    assert status == 403 and b"invite" in page and b"Two-handed euchre" in page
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
