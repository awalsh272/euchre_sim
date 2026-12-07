import json

import pandas as pd
import pytest

from cardsim.analysis import dashboard
from cardsim.analysis.four_handed import dashboard as dash4
from cardsim.analysis.four_handed.methods import THRESHOLD_VARIANTS, dd_deal_value
from cardsim.analysis.tournament import Match, cross_play, run_tournament
from cardsim.games.euchre.four_handed import FourHandedEuchre
from cardsim.games.euchre.four_handed.agents import CFRBidderAgent, HeuristicAgent
from cardsim.games.euchre.four_handed.cfr_bidding import ROLES, load_strategy, train_bidding

G = FourHandedEuchre()


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("methods")
    cfr = train_bidding(400, run_id="cfr", out_dir=out, probe_deals=100, checkpoints=3,
                        workers=1, progress=False)  # fmt: skip
    h = HeuristicAgent()
    agents = {
        "M0": h,
        "H-pilot": THRESHOLD_VARIANTS["H-pilot"],
        "M2": CFRBidderAgent(str(cfr / "strategy.npz"), n_worlds=4, min_visits=0),
    }
    matches = [*cross_play(agents, "M0"), Match((h, h), (h, h), ("M0", "M0"), ("M0", "M0"))]
    run_tournament(G, matches, 6, run_id="tour", out_dir=out, workers=1, control=dd_deal_value,
                   progress=False, extra={"methods": list(agents), "reference": "M0"})  # fmt: skip
    return out


def test_cfr_run_files(results):
    run = results / "cfr"
    man = json.loads((run / "manifest.json").read_text())
    assert man["kind"] == "cfr_bidding" and man["n_deals"] == 400
    curve = pd.read_csv(run / "curve.csv")
    assert curve["iterations"].iloc[0] == 0 and curve["iterations"].iloc[-1] == 400
    assert curve["gain_fit"].iloc[-1] < curve["gain_fit"].iloc[0]
    assert load_strategy(run / "strategy.npz").meta["iterations"] == 400
    assert list(json.loads((run / "calls.json").read_text())) == list(ROLES)


def test_methods_in_dashboard_data(results):
    d = dashboard.dashboard_data(results, variant="four_handed")
    assert d["runs"] == [] and not d["skipped"]
    (t,) = d["methods"]["tournaments"]
    cp = t["crossplay"]
    assert cp["methods"] == ["M0", "H-pilot", "M2"] and cp["reference"] == "M0"
    assert len(cp["cells"]) == 6
    m0 = next(c for c in cp["cells"] if c["x"] == c["y"] == "M0")
    assert m0["mean"] == 0.0 and m0["partner_effect"] is None
    assert any(c["partner_effect"] is not None for c in cp["cells"])
    assert [m["label"] for m in t["matches"] if m["group"] != "crossplay"] == ["M0 vs M0"]
    (c,) = d["methods"]["cfr"]
    assert c["curve"][-1]["iterations"] == 400 and set(c["calls"]) == set(ROLES)
    json.dumps(d, allow_nan=False)
    html = dashboard.render_html(d)
    assert "function methodsView" in html and "Cross-play" in html


def test_summaries_direct(results):
    assert dash4.tournament_summary("tour", results)["manifest"]["n_pairs"] == 6
    assert dash4.cfr_summary("cfr", results)["manifest"]["abstraction"] == "buckets-1"
