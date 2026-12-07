"""Tables for a four-handed bidding study (the numbers in docs/findings/four_handed_pilot.md).

Usage::

    uv run python scripts/four_handed/analyse_bid_study.py RUN[+RUN...] [--results-dir DIR]

Prints, per decision role: the solver's call and alone rates (all positions and the
positions a table of heuristic bots reaches), the heuristic's agreement and EV lost, the
best order-up / call threshold on the point count with its paired gain over the
heuristic's, the gain of bidding at each count, and the best alone threshold.
"""

from __future__ import annotations

import argparse

from cardsim.analysis.four_handed.dashboard import run_summary


def _pm(x: dict | None, key: str = "mean", se: str = "se", d: int = 3) -> str:
    if not x or x.get(key) is None:
        return "-"
    s = x.get(se)
    return f"{x[key]:.{d}f}" + (f" ± {s:.{d}f}" if s is not None else "")


def _pct(x: dict | None) -> str:
    if not x or x.get("rate") is None:
        return "-"
    return f"{100 * x['rate']:.1f}% ± {100 * (x['se'] or 0):.1f}"


def main() -> None:
    """Print the study tables."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    s = run_summary(args.run, args.results_dir)
    m = s["manifest"]
    print(f"{s['run_id']}: {m['n_deals']} deals x {m['n_samples']} worlds ({m['worlds']})\n")

    print("## Call rates by seat and round")
    print(
        "| role | n | solver calls | alone | heuristic calls | heuristic = best | "
        "heuristic EV lost | best EV | pass EV | reached n | solver calls (reached) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for role, r in s["roles"].items():
        a, re_ = r["all"], r["reached"]
        print(
            f"| {role} | {r['n']} | {_pct(a['call_rate'])} | {_pct(a['alone_rate'])} | "
            f"{_pct(a['heuristic_call_rate'])} | {_pct(a['heuristic_agree'])} | "
            f"{_pm(a['heuristic_ev_lost'])} | {_pm(a['best_ev'])} | {_pm(a['pass_ev'])} | "
            f"{r['n_reached']} | {_pct(re_['call_rate']) if re_ else '-'} |"
        )

    print("\n## Bid threshold on the point count (partnered bids only)")
    print(
        "| role | heuristic t | EV at heuristic t | best t | EV at best t | "
        "best t vs heuristic (paired) | best t, reached rows | counts: bid / close |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for role, r in s["roles"].items():
        th = r["threshold"]
        if not th["curve"]:
            continue
        h = next(c for c in th["curve"] if c["t"] == th["heuristic_t"])
        b = th["best"]
        tr = r["threshold_reached"]
        bid = [c["count"] for c in th["by_count"] if c["verdict"] == "bid"]
        close = [c["count"] for c in th["by_count"] if c["verdict"] == "close"]
        print(
            f"| {role} | {th['heuristic_t']} | {_pm(h, 'ev')} | {b['t']} | {_pm(b, 'ev')} | "
            f"{_pm(b, 'vs_heuristic', 'vs_heuristic_se')} | "
            f"{tr['best']['t'] if tr and tr['best'] else '-'} | "
            f"bid from {min(bid) if bid else '-'}; close {close} |"
        )

    print("\n## Gain of bidding over passing, by count")
    for role, r in s["roles"].items():
        rows = [c for c in r["threshold"]["by_count"] if c["n"] >= 30]
        if not rows:
            continue
        cells = ", ".join(
            f"{c['count']}: {c['gain']:+.2f}±{c['gain_se']:.2f} "
            f"({100 * c['p_bid_best']:.0f}%, n {c['n']})"
            for c in rows
        )
        print(f"- {role}: {cells}")

    print("\n## Going alone (hands that bid and hold the right bower)")
    print(
        "| role | rows | heuristic t | best t | best t vs heuristic (paired) | "
        "gain of alone at count >= 17 with right |"
    )
    print("|---|---|---|---|---|---|")
    for role, r in s["roles"].items():
        a = r["alone"]
        if not a["curve"]:
            continue
        hi = [c for c in a["by_count"] if c["count"] >= 17 and c["right"]]
        n = sum(c["n"] for c in hi)
        g = sum(c["gain"] * c["n"] for c in hi) / n if n else float("nan")
        print(
            f"| {role} | {a['curve'][0]['n']} | {a['heuristic_t']} | {a['best']['t']} | "
            f"{_pm(a['best'], 'vs_heuristic', 'vs_heuristic_se')} | {g:+.3f} (n {n}) |"
        )


if __name__ == "__main__":
    main()
