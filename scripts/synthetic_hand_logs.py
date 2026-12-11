"""Write synthetic hand logs: bots play the human's seat through the web game code path.

Each synthetic player is a bot standing in for a family member, playing whole matches
in :class:`~cardsim.web.two_handed.WebGame` and
:class:`~cardsim.web.four_handed.FourHandedWebGame` with a
:class:`~cardsim.web.hand_log.HandLog`, exactly as the web server drives them (the
moves go through ``act`` as strings, with hints, undos and the odd abandoned hand), so
the logs look like the hosted app's. Timestamps are then spread over past weeks so the
trend has something to show. For testing ``cardsim players``; not real data.

Usage::

    uv run python scripts/synthetic_hand_logs.py OUT_DIR [--hands 40] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from cardsim.games.euchre.four_handed.agents import HeuristicAgent as Heuristic4
from cardsim.games.euchre.four_handed.agents import PIMCAgent as PIMC4
from cardsim.games.euchre.four_handed.tracker import bid_name
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.games.euchre.two_handed.agents import HeuristicAgent as Heuristic2
from cardsim.games.euchre.two_handed.agents import PIMCAgent as PIMC2
from cardsim.web.four_handed import FourHandedWebGame
from cardsim.web.hand_log import HandLog
from cardsim.web.two_handed import WebGame
from cardsim.web.two_handed import _name as name2

PLAYERS = {
    # name: (agent per variant, chance of a random move, chance of a hint, chance of an undo)
    "me": ({"two_handed": lambda: PIMC2(n_worlds=20), "four_handed": lambda: PIMC4(n_worlds=20)},
           0.02, 0.3, 0.05),
    "Dad": ({"two_handed": Heuristic2, "four_handed": Heuristic4}, 0.08, 0.1, 0.02),
    "Kid": ({"two_handed": Heuristic2, "four_handed": Heuristic4}, 0.3, 0.05, 0.1),
}  # fmt: skip


def _move(g: Any, action: int) -> str:
    if isinstance(g, WebGame):
        return name2(action)
    from cardsim.games.euchre.four_handed.game import Phase

    if g.state.phase in (Phase.BID_R1, Phase.BID_R2):
        return bid_name(action)
    return EUCHRE_SPEC.name(action)


def play_hand(g: Any, agent: Any, rng: np.random.Generator, noise: float, hint: float,
              undo: float, samples: int) -> None:  # fmt: skip
    """Play the human's seat until the hand ends."""
    while not g._is_done(g.state):
        legal = g.tracker.legal_moves()
        if rng.random() < hint:
            g.hint(samples)
        good = _move(g, agent.act(g.game, g.state, rng))
        if rng.random() < undo and len(legal) > 1:
            g.act(str(rng.choice([m for m in legal if m != good])))  # a slip, taken back
            g.undo()
            continue_with = good
        elif rng.random() < noise:
            continue_with = str(rng.choice(legal))
        else:
            continue_with = good
        g.act(continue_with)


def main() -> None:
    """Run the script."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="folder for the hand logs")
    ap.add_argument("--hands", type=int, default=40, help="hands per player and variant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=20, help="worlds per hint")
    ap.add_argument("--weeks", type=int, default=10, help="spread timestamps over this many weeks")
    args = ap.parse_args()
    out = Path(args.out)
    log = HandLog(out, names=True)
    rng = np.random.default_rng(args.seed)
    for k, (player, (agents, noise, hint, undo)) in enumerate(PLAYERS.items()):
        for variant, cls in (("two_handed", WebGame), ("four_handed", FourHandedWebGame)):
            g = cls(seed=args.seed + 17 * k, samples=args.samples, bot="heuristic", hand_log=log)
            g.set_player(player)
            agent = agents[variant]()
            for i in range(args.hands):
                if i:
                    g.new_hand()
                if rng.random() < 0.03 and g.tracker.legal_moves():  # left unfinished
                    g.act(g.tracker.legal_moves()[0])
                    continue
                play_hand(g, agent, rng, noise, hint, undo, args.samples)
                if rng.random() < 0.2:
                    g.review(args.samples)
            g.close_hand_log()
            print(f"{player} {variant}: {args.hands} hands", flush=True)
    # Spread the timestamps over past weeks, in play order, so the trend has months.
    files = sorted(out.glob("*.jsonl"))
    recs = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    for f in files:
        f.unlink()
    start = datetime.now(UTC) - timedelta(weeks=args.weeks)
    groups: dict[tuple[str, str], list[str]] = {}
    for r in recs:  # each player's hands, in play order, spread over the whole span
        ids = groups.setdefault((r["player"], r["variant"]), [])
        if r["hand_id"] not in ids:
            ids.append(r["hand_id"])
    order = {h: (i + 0.5) / len(ids) for ids in groups.values() for i, h in enumerate(ids)}
    for r in recs:
        t = start + timedelta(weeks=args.weeks) * order[r["hand_id"]]
        r["started"] = t.isoformat(timespec="milliseconds")
        r["ended"] = (t + timedelta(minutes=2)).isoformat(timespec="milliseconds")
        with (out / f"{t:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(order)} hands in {out}")


if __name__ == "__main__":
    main()
