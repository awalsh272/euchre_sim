"""Command-line interface: ``uv run cardsim <command> ...``.

Commands
--------
simulate      Play hands between agents and summarize the outcomes.
analyze-deal  Value every bid option for one deal or one holding.
study         Run a batch bidding study and write results/<run_id>/.
summarize     Summarize a stored study run.
list-runs     List stored study runs.
dashboard     Write a self-contained HTML dashboard of every stored study.
table         Track a real hand from your seat in a JSON file (new, bid, play, reveal, show).
advise        Analyze your current decision in a tracked hand.
assistant     Chat with the LLM coach about a tracked hand (needs ``--extra agent``).
play-web      Play against the bot in the browser, with hints and the coach.
invite        Add, list or revoke invites for ``play-web --public``.
players       Player stats from web hand logs: grade decisions into decision rows, write a page.

Every command accepts ``--json`` for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cardsim.analysis import query
from cardsim.analysis.dashboard import write_dashboard
from cardsim.analysis.players import MIN_DECISIONS, MIN_HANDS, TEST_PLAYERS
from cardsim.analysis.study import StudySpec, run_study
from cardsim.analysis.two_handed.advice import ADVICE_WORLDS, advise, options_table
from cardsim.analysis.two_handed.bidding import PASS_MODES, BidEvaluation, evaluate_bid
from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import BACKENDS, EFFORTS, make_backend
from cardsim.assistant.coaches import DEFAULT_COACH_VERSION, CoachConfig, list_versions
from cardsim.assistant.tracing import TRACE_KINDS, Tracer, load_salt, make_tracer
from cardsim.assistant.two_handed.tools import TableSession
from cardsim.core.agents import RandomAgent
from cardsim.core.config import load_game
from cardsim.core.simulate import run_many
from cardsim.games.euchre.two_handed.agents import (
    SUIT_RULES,
    HeuristicAgent,
    PIMCAgent,
    RulePlayAgent,
)
from cardsim.games.euchre.two_handed.game import PASS, TwoHandedEuchre
from cardsim.games.euchre.two_handed.tracker import TableTracker
from cardsim.variants import variant_for_game

__all__ = ["build_parser", "main"]

_AGENTS = {"heuristic": HeuristicAgent, "pimc": PIMCAgent, "rules": RulePlayAgent,
           "random": RandomAgent}  # fmt: skip


def _game(path: str | None) -> TwoHandedEuchre:
    return load_game(path) if path else TwoHandedEuchre()


def _emit(data: Any, as_json: bool, text: str) -> None:
    if as_json:
        json.dump(data, sys.stdout, indent=2, default=_json_default)
        sys.stdout.write("\n")
    else:
        print(text)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer | np.floating):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


# --------------------------------------------------------------------- simulate
def cmd_simulate(args: argparse.Namespace) -> None:
    """Run ``simulate``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    game = _game(args.config)
    names = args.agents.split(",")
    if len(names) == 1:
        names = names * game.num_players
    table = variant_for_game(game.name).load("agents")
    agents = [RandomAgent() if n == "random" else table[n]() for n in names]
    results = [r.to_dict() for r in run_many(game, agents, n=args.n, seed=args.seed)]
    if game.num_players == 4:
        _emit_four_handed(game, names, results, args)
        return
    called = [r for r in results if r["caller"] >= 0]
    make = [r["caller_tricks"] >= game.config.tricks_to_make for r in called]
    summary = {
        "hands": len(results),
        "agents": names,
        "mean_points": [float(np.mean([r[f"points_p{i}"] for r in results])) for i in (0, 1)],
        "stuck_rate": float(np.mean([r["stuck"] for r in called])) if called else None,
        "make_rate": float(np.mean(make)) if called else None,
        "mean_caller_tricks": float(np.mean([r["caller_tricks"] for r in called]))
        if called
        else None,
    }
    text = "\n".join(f"{k:>20}: {v}" for k, v in summary.items())
    _emit({"summary": summary, "hands": results} if args.hands else summary, args.json, text)


def _emit_four_handed(game, names: list[str], results: list[dict], args) -> None:
    called = [r for r in results if r["maker"] >= 0]
    make = [r["maker_tricks"] >= game.config.tricks_to_make for r in called]
    summary = {
        "hands": len(results),
        "agents": names,
        "mean_points": [float(np.mean([r[f"points_p{i}"] for r in results])) for i in (0, 1)],
        "round1_rate": float(np.mean([r["round"] == 1 for r in called])) if called else None,
        "alone_rate": float(np.mean([r["alone"] for r in called])) if called else None,
        "make_rate": float(np.mean(make)) if called else None,
        "mean_maker_tricks": float(np.mean([r["maker_tricks"] for r in called]))
        if called
        else None,
    }
    text = "\n".join(f"{k:>20}: {v}" for k, v in summary.items())
    _emit({"summary": summary, "hands": results} if args.hands else summary, args.json, text)


# ----------------------------------------------------------------- analyze-deal
def _bid_table(ev: BidEvaluation) -> str:
    lines = [
        f"{'option':<10}{'EV':>8}{'±SE':>7}{'P(make)':>9}{'P(march)':>10}"
        f"{'P(euchred)':>12}{'tricks':>8}"
    ]
    for name, a in ev.options.items():
        m = a.metrics
        lines.append(
            f"{name:<10}{m['ev'].mean:>8.3f}{m['ev'].std_err:>7.3f}{m['make'].mean:>9.3f}"
            f"{m['march'].mean:>10.3f}{m['euchred'].mean:>12.3f}{m['caller_tricks'].mean:>8.2f}"
        )
    lines.append(f"best: {ev.best()}   ({ev.result.n_worlds} worlds, {ev.result.mode})")
    if ev.role == "non_dealer":
        lines.append("pass: make/march/euchred/tricks describe the dealer as caller")
    lines += [f"note: {n}" for n in ev.notes]
    return "\n".join(lines)


def cmd_analyze_deal(args: argparse.Namespace) -> None:
    """Run ``analyze-deal``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    game = _game(args.config)
    if args.hand:
        if not (args.up and args.opp_up):
            raise SystemExit("--hand needs --up and --opp-up")
        spec = {"hand": args.hand, "up": args.up, "opp_up": args.opp_up, "role": args.role}
        state = query.hand_state(spec, seed=args.seed)
    else:
        rng = np.random.default_rng(args.seed)
        state = game.new_state(rng, dealer=args.dealer)
        if args.role == "dealer_stuck":
            state = game.apply(state, PASS)
    ev = evaluate_bid(game, state, pass_mode=args.pass_mode, mode=args.mode,
                      n_samples=args.samples, suit_rule=args.suit_rule,
                      seed=args.seed)  # fmt: skip
    obs = game.observation(state, state.to_act)
    data = {"seed": args.seed, "view": str(obs), **ev.to_dict()}
    _emit(data, args.json, f"{obs}\n\n{_bid_table(ev)}")


# ------------------------------------------------------------------------ study
def cmd_study(args: argparse.Namespace) -> None:
    """Run ``study``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    game = _game(args.config)
    spec = StudySpec(
        n_deals=args.n,
        seed=args.seed,
        n_samples=args.samples,
        mode=args.mode,
        pass_mode=args.pass_mode,
        suit_rule=args.suit_rule,
        nested_samples=args.nested_samples,
        game=game.name,
    )
    run_dir = run_study(game, spec, args.out, run_id=args.run_id, workers=args.workers,
                        config_path=args.config, progress=not args.json)  # fmt: skip
    manifest = query.load_manifest(run_dir.name, run_dir.parent)
    _emit(
        manifest,
        args.json,
        f"wrote {run_dir} ({manifest['n_records']} records, {manifest['elapsed_seconds']}s)",
    )


# -------------------------------------------------------------------- summarize
def summarize_run(run_id: str, results_dir: str) -> dict[str, Any]:
    """Summarize a stored bidding study per decision role.

    Parameters
    ----------
    run_id : str
        Run folder name.
    results_dir : str
        Directory holding run folders.

    Returns
    -------
    dict
        Manifest highlights and, per role, decision counts, best-option
        frequencies, call rate, value of the best call, and how often the heuristic
        agent's choice matches the best option.
    """
    df = query.load_run(run_id, results_dir)
    man = query.load_manifest(run_id, results_dir)
    out: dict[str, Any] = {
        "run_id": run_id,
        "n_deals": man["n_deals"],
        "n_samples": man["n_samples"],
        "pass_mode": man["pass_mode"],
        "roles": {},
    }
    for role, sub in df.groupby("decision_role"):
        best = query.call_success_rate(sub, "best_call")
        out["roles"][role] = {
            "n": len(sub),
            "best_action_counts": sub["best_action"].value_counts().to_dict(),
            "call_rate": best["call_rate"],
            "mean_best_ev": float(sub["best_ev"].mean()),
            "best_call": {k: best[k] for k in ("ev", "ev_se", "p_make", "p_march", "p_euchred")},
            "heuristic_matches_best": float((sub["heuristic_action"] == sub["best_action"]).mean()),
            "heuristic_ev_loss": float(
                (
                    sub["best_ev"]
                    - [sub.at[i, f"ev_{a}"] for i, a in sub["heuristic_action"].items()]
                ).mean()
            ),
        }
    return out


def _summary_text(s: dict[str, Any]) -> str:
    lines = [f"run {s['run_id']}: {s['n_deals']} deals x {s['n_samples']} worlds, "
             f"pass_mode={s['pass_mode']}"]  # fmt: skip
    for role, r in s["roles"].items():
        b = r["best_call"]
        counts = ", ".join(f"{k}={v}" for k, v in r["best_action_counts"].items())
        lines += [
            f"\n[{role}] n={r['n']}",
            f"  best action counts : {counts}",
            f"  call rate          : {r['call_rate']:.3f}",
            f"  mean best EV       : {r['mean_best_ev']:.3f}",
            f"  best call          : EV {b['ev']:.3f} ± {b['ev_se']:.3f}, "
            f"P(make) {b['p_make']:.3f}, P(march) {b['p_march']:.3f}, "
            f"P(euchred) {b['p_euchred']:.3f}",
            f"  heuristic = best   : {r['heuristic_matches_best']:.3f} "
            f"(mean EV lost {r['heuristic_ev_loss']:.3f})",
        ]
    return "\n".join(lines)


def cmd_summarize(args: argparse.Namespace) -> None:
    """Run ``summarize``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    s = summarize_run(args.run_id, args.results_dir)
    _emit(s, args.json, _summary_text(s))


def cmd_list_runs(args: argparse.Namespace) -> None:
    """Run ``list-runs``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    df = query.list_runs(args.results_dir, game=args.game)
    _emit(df.to_dict(orient="records"), args.json, df.to_string() if len(df) else "no runs")


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Run ``dashboard``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    path, data = write_dashboard(args.results_dir, args.out, variant=args.variant)
    info = {
        "out": str(path.resolve()),
        "runs": [r["run_id"] for r in data["runs"]],
        "skipped": data["skipped"],
    }
    text = f"wrote {path} ({len(info['runs'])} runs)"
    text += "".join(f"\n  skipped {k['run_id']}: {k['reason']}" for k in data["skipped"])
    _emit(info, args.json, text)


# ------------------------------------------------------------- table / advise
def _load_table(path: str) -> TableTracker:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"no tracked hand at {path}; start one with `cardsim table new`")
    return TableTracker.from_dict(json.loads(p.read_text()))


def _table_text(t: TableTracker) -> str:
    v = t.summary()
    lines = [
        f"phase {v['phase']}   you are seat {v['you']} (dealer: seat {v['dealer']})   "
        f"trump {v['trump'] or '-'}   caller {v['caller'] if v['caller'] is not None else '-'}",
        f"  your hand : {' '.join(v['your_hand'])}",
        f"  your table: {' '.join(v['your_table'])}   (stacks 0-3)",
        f"  opp table : {' '.join(v['opp_table'])}   opp hand: {v['opp_hand_size']} cards",
        f"  trick: {' '.join(v['trick']) or '-'}   tricks won: you {v['tricks_won']['you']}, "
        f"opp {v['tricks_won']['opp']}",
        f"  to act: {v['to_act'] or '-'}   legal: {' '.join(v['legal_moves']) or '-'}",
    ]
    for r in v["pending_reveals"]:
        lines.append(f"  waiting for: seat {r['seat']} stack {r['stack']} turned up (use reveal)")
    if v["points"] is not None:
        lines.append(f"  hand over: points seat0={v['points'][0]} seat1={v['points'][1]}")
    return "\n".join(lines)


def cmd_table(args: argparse.Namespace) -> None:
    """Run ``table``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    path = Path(args.table)
    try:
        if args.action == "new":
            if not (args.hand and args.up and args.opp_up) or args.seat is None:
                raise SystemExit("new needs --seat, --dealer, --hand, --up and --opp-up")
            if path.exists() and not args.force:
                raise SystemExit(f"{path} exists; pass --force to start over")
            t = TableTracker.new(args.seat, args.dealer, args.hand, args.up, args.opp_up,
                                 game=_game(args.config))  # fmt: skip
        else:
            t = _load_table(args.table)
            if args.action == "bid":
                t.bid(_need(args.value, "bid"))
            elif args.action == "play":
                t.play(_need(args.value, "card"))
            elif args.action == "reveal":
                if args.seat is None or args.stack is None:
                    raise SystemExit("reveal needs --seat, --stack and the card")
                t.reveal(args.seat, args.stack, _need(args.value, "card"))
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.action != "show":
        path.write_text(json.dumps(t.to_dict(), indent=2) + "\n")
    _emit(t.summary(), args.json, _table_text(t))


def _need(value: str | None, what: str) -> str:
    if not value:
        raise SystemExit(f"give the {what}")
    return value


def cmd_advise(args: argparse.Namespace) -> None:
    """Run ``advise``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    t = _load_table(args.table)
    try:
        a = advise(t, n_samples=args.samples, pass_mode=args.pass_mode, seed=args.seed,
                   worlds=args.worlds)  # fmt: skip
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    text = f"{_table_text(t)}\n\n{options_table(a)}\n" + "\n".join(f"note: {n}" for n in a["notes"])
    _emit(a, args.json, text)


def _show_tool(name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
    shown = ", ".join(f"{k}={v}" for k, v in args.items())
    status = f"error: {result['error']}" if "error" in result else "ok"
    print(f"  [{name}({shown}) -> {status}]", file=sys.stderr)


def _coach_source(choice: str, line: str = "two_handed") -> Any:
    """Return the :class:`~cardsim.assistant.registry.CoachSource` for ``--coach``.

    ``auto`` follows the Langfuse ``production`` label when the keys are set and the
    package is installed, else the bundled default; ``production`` (or any label)
    always follows it; a version number fixes the version. Each coach line gets its
    own source: a version of another line gives this line its bundled default.
    """
    from cardsim.assistant.coaches import all_versions
    from cardsim.assistant.registry import CoachSource
    from cardsim.assistant.tracing import langfuse_client, langfuse_configured

    if choice in list_versions(line):
        return CoachSource(version=choice, line=line)
    if choice in all_versions():
        return CoachSource(line=line)
    if choice == "auto" and not langfuse_configured():
        return CoachSource(line=line)
    try:
        client = langfuse_client()
    except RuntimeError as exc:
        if choice == "auto":
            print(f"coach: not following the production label ({exc})", file=sys.stderr)
            return CoachSource(line=line)
        raise SystemExit(f"--coach {choice}: {exc}") from exc
    return CoachSource(client, label="production" if choice == "auto" else choice, line=line)


def _tracer(kind: str, state_dir: str, trace_dir: str | None) -> Tracer:
    """Build the tracer for ``--trace`` (JSONL files under ``<state-dir>/coach_traces``).

    ``CARDSIM_TRACE_NAMES=1`` writes invite names as player ids instead of salted hashes.
    """
    from pathlib import Path

    folder = Path(trace_dir) if trace_dir else Path(state_dir) / "coach_traces"
    salt = load_salt(state_dir) if kind != "off" else None
    names = os.environ.get("CARDSIM_TRACE_NAMES", "").strip().lower() in ("1", "true", "yes")
    try:
        return make_tracer(kind, folder=folder, salt=salt, names=names)
    except RuntimeError as exc:
        raise SystemExit(f"--trace {kind}: {exc}") from exc


def cmd_assistant(args: argparse.Namespace) -> None:
    """Run ``assistant``: a chat loop (or one-shot ``--ask``) with the LLM coach.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    four = args.variant == "four_handed"
    if four:
        from cardsim.assistant.four_handed.tools import FourHandedSession

        kw = {"game": load_game(args.config)} if args.config else {}
        session: Any = FourHandedSession.from_file(args.table, samples=args.samples,
                                                   results_dir=args.results_dir,
                                                   bidder=args.bidder, **kw)  # fmt: skip
    else:
        session = TableSession.from_file(args.table, game=_game(args.config),
                                         samples=args.samples, pass_mode=args.pass_mode,
                                         results_dir=args.results_dir)  # fmt: skip
    choice = _coach_source(args.coach, session.line).current()
    coach = choice.coach
    model = args.model or (coach.model if args.backend == "anthropic" else None)
    try:
        backend = make_backend(args.backend, model=model, base_url=args.base_url,
                               effort=args.effort or coach.effort)  # fmt: skip
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    tracer = _tracer(args.trace, args.state_dir, args.trace_dir)
    bot = Assistant(session, backend, coach=coach, tracer=tracer,
                    on_tool=None if args.quiet else _show_tool)  # fmt: skip
    import secrets

    bot.trace_context.update(conversation=secrets.token_hex(6), prompt=choice.prompt)
    try:
        _assistant_loop(args, session, backend, bot)
    finally:
        tracer.close()


def _assistant_loop(args: argparse.Namespace, session: TableSession, backend: Any,
                    bot: Assistant) -> None:  # fmt: skip
    if args.ask:
        for q in args.ask:
            print(bot.ask(q))
        return
    where = "tracking " + args.table if session.tracker else f"no hand yet ({args.table})"
    print(f"euchre coach {bot.coach.version} ({backend.name}: {getattr(backend, 'model', '')}), "
          f"{where}.")  # fmt: skip
    print("Type a question or what happened. /table shows the hand, /clear clears the chat, "
          "/quit exits.")  # fmt: skip
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return
        if line in ("/clear", "/reset"):
            bot.reset()
            print("(conversation cleared)")
            continue
        if line == "/table":
            if session.tracker is None:
                print("(no hand)")
            elif session.line == "two_handed":
                print(_table_text(session.tracker))
            else:
                print(json.dumps(session.tracker.summary(), indent=2))
            continue
        try:
            print(f"coach> {bot.ask(line)}")
        except Exception as exc:  # network/auth errors: report and keep the session
            print(f"(model call failed: {type(exc).__name__}: {exc})", file=sys.stderr)


def _hand_log(args: argparse.Namespace) -> Any:
    """Build the ``--hand-log`` writer (files under ``<state-dir>/hand_logs``).

    Player ids follow the coach traces: the invite name with ``CARDSIM_TRACE_NAMES=1``,
    else a hash salted with the traces' salt.
    """
    from pathlib import Path

    from cardsim.web.hand_log import HandLog

    folder = Path(args.hand_log_dir) if args.hand_log_dir else Path(args.state_dir) / "hand_logs"
    names = os.environ.get("CARDSIM_TRACE_NAMES", "").strip().lower() in ("1", "true", "yes")
    return HandLog(folder, salt=load_salt(args.state_dir), names=names)


def _shipping_off(args: argparse.Namespace, reason: str, *, loud: bool) -> None:
    """Note why ``--ship-logs`` is not shipping: printed, kept for ``/healthz?deep=1``.

    ``loud``: shipping was asked for and could not start, so backups are off; logged at
    ``ERROR`` as well.
    """
    args.ship_logs_off = reason
    if loud:
        import logging

        logging.getLogger("cardsim.web.log_shipper").error(
            "log shipper: DISABLED, hand logs are not backed up (%s)", reason)  # fmt: skip
        print(f"ship logs: off -- BACKUPS DISABLED ({reason})", flush=True)
    else:
        print(f"ship logs: off ({reason})", flush=True)


def _log_shipper(args: argparse.Namespace, hand_log: Any) -> Any:
    """Start the ``--ship-logs`` uploader for the hand log, or return ``None``.

    Off unless asked for. Without the ``storage`` extra, a store or credentials it says
    why, loudly (``ERROR``, and ``/healthz?deep=1`` reports ``disabled``), and the server
    runs without shipping: shipping must never stop the game.
    ``production`` logs ship only on Fly (``FLY_APP_NAME`` set), so a local server with
    ``LANGFUSE_TRACING_ENVIRONMENT=production`` cannot write to the production prefix;
    any other environment ships only files whose every record carries it.
    """
    if not args.ship_logs:
        return None
    if hand_log is None:
        _shipping_off(args, "no hand log", loud=True)
        return None
    env = hand_log.environment
    if env == "production" and not os.environ.get("FLY_APP_NAME"):
        _shipping_off(args, "production logs ship only from the hosted app, where "
                            "FLY_APP_NAME is set; local play is 'development'",
                      loud=False)  # fmt: skip
        return None
    try:
        from cardsim.storage import open_store
        from cardsim.web.log_shipper import LogShipper

        store = open_store(args.ship_to)
        shipper = LogShipper(store, hand_log.folder, env, require_env=env != "production")
    except Exception as exc:
        _shipping_off(args, f"{type(exc).__name__}: {exc}", loud=True)
        return None
    hand_log.on_write = shipper.notify
    shipper.start()
    print(f"ship logs: {hand_log.folder} -> {store!r} (env={hand_log.environment})", flush=True)
    return shipper


def _shipping_health(args: argparse.Namespace, shipper: Any) -> Any:
    """Return the ``/healthz?deep=1`` reporter for the shipper (or for its absence).

    Returns
    -------
    callable
        No arguments; returns the shipper's public :meth:`~LogShipper.status`, or
        ``{"state": "off"}`` (not asked for) or ``{"state": "disabled", "reason"}``
        (asked for, could not start; the reason is the error's kind only, since anyone
        can read ``/healthz``).
    """
    if shipper is not None:
        return lambda: shipper.status(public=True)
    if not args.ship_logs:
        out = {"state": "off", "reason": "not asked for (--ship-logs)"}
    else:
        reason = getattr(args, "ship_logs_off", "unknown")
        out = {"state": "disabled", "reason": reason.split(":", 1)[0]}
    return lambda: dict(out)


def _close_shipper(shipper: Any) -> None:
    if shipper is not None:
        shipper.close()


def _app_health(url: str) -> dict[str, Any]:
    """Fetch ``<url>/healthz?deep=1`` and return its ``shipper`` part (``data status --url``)."""
    import urllib.error
    import urllib.request

    target = url.rstrip("/") + "/healthz?deep=1"
    req = urllib.request.Request(target, headers={"User-Agent": "cardsim-data-status"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:  # 503 still carries the JSON
        body = exc.read()
    shipper = json.loads(body).get("shipper")
    if not isinstance(shipper, dict):
        raise ValueError(f"{target}: no shipper state in the reply")
    return shipper


def cmd_data_status(args: argparse.Namespace) -> None:
    """Run ``data status``: check the hand-log shipper's heartbeat; exit 1 on a problem.

    Reads ``raw/_status/env=<env>.json`` and lists the environment's hand-log objects
    (a key that may only list ``raw/`` and read ``raw/_status/`` is enough), optionally
    asks the app (``--url``), and applies
    :func:`~cardsim.web.log_shipper.heartbeat_problems`. A scheduled GitHub Action runs
    it daily, so a failure emails the owner.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.storage import SEALED_PREFIX, SNAPSHOT_PREFIX, STATUS_PREFIX, open_store
    from cardsim.storage import status_key as key_for
    from cardsim.web.log_shipper import heartbeat_problems

    store = open_store(args.source)
    key = key_for(args.env)
    heartbeat = None
    if any(info.key == key for info in store.list(f"{STATUS_PREFIX}/")):
        heartbeat = json.loads(store.get(key))
    newest = None
    for prefix in (SEALED_PREFIX, SNAPSHOT_PREFIX):
        for info in store.list(f"{prefix}/env={args.env}/"):
            if info.modified is not None and (newest is None or info.modified > newest):
                newest = info.modified
    app = None
    problems: list[str] = []
    if args.url:
        try:
            app = _app_health(args.url)
        except Exception as exc:
            problems.append(f"could not ask the app ({type(exc).__name__}: {exc})")
    problems += heartbeat_problems(heartbeat, newest_log=newest, app=app,
                                   slack=60 * args.slack_minutes)  # fmt: skip
    print(f"heartbeat {key} in {store!r}:")
    if heartbeat is None:
        print("  (none)")
    else:
        for name in ("state", "updated", "last_ok", "last_error", "last_error_message", "errors",
                     "heartbeat_errors", "last_sealed_day", "last_hand", "version"):  # fmt: skip
            print(f"  {name}: {heartbeat.get(name)}")
    print(f"newest hand log in the bucket: {newest.isoformat() if newest else 'none'}")
    if app is not None:
        print(f"app: shipping {app.get('state')}, last hand {app.get('last_hand')}")
    if problems:
        print("PROBLEMS:")
        print("\n".join(f"  - {p}" for p in problems))
        raise SystemExit(1)
    print("ok")


def cmd_data_pull(args: argparse.Namespace) -> None:
    """Run ``data pull``: mirror the bucket's ``raw/`` (or a ``derived/`` folder) locally.

    A ``derived/...`` prefix is copied by :func:`~cardsim.storage.pull_verified`: only
    the files its manifest lists, each checked against it, retried if a push is running.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.storage import open_store, pull, pull_verified

    store, prefix = open_store(args.source), args.prefix
    if prefix.startswith("derived/"):
        to = Path(args.to) / prefix.strip("/")
        try:
            copied = pull_verified(store, prefix, to)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"pull {prefix}: {exc}") from None
        print(f"copied {len(copied)} file(s) to {to}, all matching the manifest")
        return
    copied = pull(store, args.to, prefix)
    print(f"copied {len(copied)} object(s) to {args.to}")


def _local_hand_logs() -> Path:
    """Return the local app's hand-log folder (``$CARDSIM_STATE_DIR/hand_logs``)."""
    return Path(os.environ.get("CARDSIM_STATE_DIR", ".cardsim-state")) / "hand_logs"


def _state_logs() -> list[Path]:
    """Return the app's folders that name players: hand logs and coach traces."""
    return [_local_hand_logs(), _local_hand_logs().with_name("coach_traces")]


def cmd_data_ship_dev(args: argparse.Namespace) -> None:
    """Run ``data ship-dev``: upload local ``development`` hand logs, once, on purpose.

    Closed days are sealed and today's file is snapshotted, exactly as the hosted
    shipper does, but always under ``env=development``. Every file is checked first:
    one with a record of another environment (or none) stops the run before anything
    is uploaded.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    import logging

    from cardsim.storage import open_store
    from cardsim.web.log_shipper import LogShipper, wrong_environment

    env = "development"
    folder = Path(args.source) if args.source else _local_hand_logs()
    files = sorted(folder.glob("????-??-??.jsonl")) if folder.is_dir() else []
    if not files:
        raise SystemExit(f"no hand logs in {folder}")
    bad = [(p.name, n) for p in files if (n := wrong_environment(p.read_bytes(), env))]
    if bad:
        lines = "\n".join(f"  {name}: {n} record(s)" for name, n in bad)
        raise SystemExit(f"not shipped: records not in environment {env!r} (a production "
                         f"copy in this folder?) in\n{lines}")  # fmt: skip
    store = open_store(args.to)
    shipper = LogShipper(store, folder, env, require_env=True, heartbeat=False)
    print(f"ship-dev: {folder} -> {store!r} (env={env})")
    if args.dry_run:
        print("\n".join(shipper.plan()))
        print("dry run: nothing uploaded")
        return
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    shipper.ship_once(force=True)
    if shipper.errors:
        raise SystemExit(f"ship-dev: {shipper.errors} error(s); see above")
    print(f"done: {len(files)} day file(s) shipped or already there")


def cmd_data_restore(args: argparse.Namespace) -> None:
    """Run ``data restore``: rebuild a hand-log folder from the bucket or a mirror.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.storage import open_store, restore

    files = restore(open_store(args.source), args.to, environment=args.env, day=args.day)
    print(f"wrote {len(files)} day file(s) to {args.to}")


def cmd_data_restore_drill(args: argparse.Namespace) -> None:
    """Run ``data restore-drill``: restore to a temp folder and compare with the volume.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.storage import open_store, restore_drill

    results = restore_drill(open_store(args.source), args.against, environment=args.env)
    if not results:
        raise SystemExit("restore drill: no days in the backup or the source")
    for r in results:
        if r.status != "match" or args.verbose:
            print(f"  {r.day}  {r.status}")
    bad = [r for r in results if not r.ok]
    n_match = sum(r.status == "match" for r in results)
    print(f"restore drill ({args.env}): {n_match} of {len(results)} day(s) match"
          + (f", {len(bad)} problem(s)" if bad else ""))  # fmt: skip
    if bad:
        raise SystemExit(1)


def cmd_data_generate(args: argparse.Namespace) -> None:
    """Run ``data generate``: play and label self-play deals, then assemble the version.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    try:
        from cardsim.data.generate import GenConfig, assemble, generate
    except ImportError as exc:
        msg = f"data generate needs the data extra: uv sync --extra data ({exc})"
        raise SystemExit(msg) from None
    lo, _, hi = args.seeds.partition(":")
    cfg = GenConfig(args.dataset, args.version, n_worlds=args.worlds_n, worlds=args.worlds,
                    ref_n_worlds=args.ref_worlds, epsilon=args.epsilon, chunk=args.chunk,
                    bid_n_worlds=args.bid_worlds, bid_pass_mode=args.bid_pass_mode)  # fmt: skip
    folder = generate(args.out, cfg, range(int(lo), int(hi)), workers=args.workers,
                      reuse=args.reuse)  # fmt: skip
    if args.no_assemble:
        print(
            f"chunks in {folder.parent / '_work' / folder.name}; when all are done: "
            f"cardsim data assemble {folder}"
        )
        return
    assemble(folder, parent=args.parent)
    print(f"assembled {folder}; check it with: cardsim data check {folder}")


def cmd_data_assemble(args: argparse.Namespace) -> None:
    """Run ``data assemble``: turn a version's finished chunks into its tables and card.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.data.generate import assemble

    print(f"assembled {assemble(args.folder, parent=args.parent)}")


def cmd_data_push(args: argparse.Namespace) -> None:
    """Run ``data push``: upload an assembled dataset version to the bucket.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.storage import open_store, push_folder

    folder = Path(args.folder)
    if not (folder / "card.json").exists():
        raise SystemExit(f"{folder} has no card.json: assemble it first")
    card = json.loads((folder / "card.json").read_text())
    prefix = f"generated/{card['dataset']}/{card['version']}"
    if args.skip_check:
        print("WARNING: pushing without data check (--skip-check); recorded in push.json")
        check = None
    else:
        from cardsim.data.check import check_paths

        print(f"checking {folder} first (--skip-check to skip; it replays every decision)",
              flush=True)  # fmt: skip
        report = check_paths([folder])
        for issue in report.issues[:20]:
            print(issue)
        check = report.summary()
        if not report.ok:
            raise SystemExit(f"not pushed: {folder} fails data check\n{check}")
        print(check)
    _write_push_record(folder, check)
    keys = push_folder(open_store(args.to), folder, prefix)
    print(f"uploaded {len(keys)} file(s) to {prefix}/")


def _write_push_record(folder: Path, check: str | None) -> None:
    """Write ``push.json``: whether the version was checked before the push, and by what.

    It goes up with the version (before ``MANIFEST.sha256`` and ``card.json``). Its
    content depends only on the check and the code, so a rerun of an interrupted push
    writes the same bytes and resumes; a rerun that differs (a check skipped the first
    time) is refused by ``push_folder`` as a different object.
    """
    from cardsim import __version__
    from cardsim.data.provenance import code_provenance

    prov = code_provenance()
    record = {"checked": check is not None, "skip_check": check is None, "check": check,
              "git_describe": prov["git_describe"], "cardsim_version": __version__}  # fmt: skip
    (folder / "push.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def cmd_data_profile(args: argparse.Namespace) -> None:
    """Run ``data profile``: the statistical profile of a dataset version.

    Writes ``profile.json`` into the version folder if it has none (assemble writes
    one; older versions lack it); with ``--out``, there instead.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.data.profile import profile_dataset, summary

    folder = Path(args.folder)
    if not (folder / "card.json").exists():
        raise SystemExit(f"{folder} has no card.json: assemble it first")
    prof = profile_dataset(folder)
    text = json.dumps(prof, indent=1)
    out = Path(args.out) if args.out else folder / "profile.json"
    if args.json:
        print(text)
    else:
        print(summary(prof))
    if out.exists() and not args.out:
        same = json.loads(out.read_text(encoding="utf-8")) == json.loads(text)
        if not same:
            raise SystemExit(f"{out} exists and differs from the tables' profile (run data "
                             "check)")  # fmt: skip
        print(f"{out} is up to date")
        return
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")


def cmd_data_forget(args: argparse.Namespace) -> None:
    """Run ``data forget``: find (and with ``--apply`` delete) one person's data.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.forget import apply_forget, plan_forget
    from cardsim.storage import open_store

    store = None if args.local_only else open_store(args.source)
    defaults = ("data/mirror", "results/players", *map(str, _state_logs()))
    local = args.local or [p for p in defaults if Path(p).exists()]
    plan = plan_forget(store, args.name, local=local)
    print(plan.summary())
    if not plan.found:
        print("nothing found")
        return
    if not args.apply:
        print("dry run: nothing changed (--apply to do it, under the owner's aws login)")
        return
    entry = apply_forget(store, plan)
    print(f"done; logged {json.dumps(entry)}")
    print("next: rebuild the stats without them (cardsim players LOGS --push), revoke "
          "their invite (cardsim invite), remove their Langfuse user if the coach traced "
          "them")  # fmt: skip


def cmd_data_redact(args: argparse.Namespace) -> None:
    """Run ``data redact``: drop one person's hands and coach traces from local files.

    Without paths: ``$CARDSIM_STATE_DIR``'s ``hand_logs`` and ``coach_traces`` (on Fly,
    ``/data``).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.forget import redact_files

    paths = args.paths or [p for p in _state_logs() if p.exists()]
    if not paths:
        raise SystemExit("no hand logs or coach traces under $CARDSIM_STATE_DIR; name the paths")
    plan = redact_files(paths, args.player, apply=args.apply)
    print(plan.summary())
    if plan.found and not args.apply:
        print("dry run: nothing changed (--apply to do it)")


def cmd_data_check(args: argparse.Namespace) -> None:
    """Run ``data check``: validate data files; exit 1 if anything fails.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    try:
        from cardsim.data.check import check_paths
    except ImportError as exc:
        raise SystemExit(
            f"cardsim data needs the data extra (uv sync --extra data): {exc}"
        ) from None
    report = check_paths(args.paths)
    if args.against:
        from cardsim.data.check import check_against

        if len(args.paths) != 1 or not (Path(args.paths[0]) / "card.json").exists():
            raise SystemExit("--against needs exactly one dataset version folder")
        check_against(args.paths[0], args.against, report)
    for issue in report.issues[: args.show]:
        print(issue)
    if len(report.issues) > args.show:
        print(f"... and {report.counts['issues'] - args.show} more")
    for note in report.notes:
        print(f"note: {note}")
    print(report.summary())
    if not report.ok:
        raise SystemExit(1)


def cmd_players(args: argparse.Namespace) -> None:
    """Run ``players``: grade logged hands (cached) and write the Player stats page.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.analysis.players import build_players

    if not args.no_grade:
        try:
            import pyarrow  # noqa: F401
            import pydantic  # noqa: F401
        except ImportError:
            raise SystemExit("grading writes decision-table rows: uv sync --extra data "
                             "(or --no-grade for the base stats)") from None  # fmt: skip

    def progress(done: int, total: int) -> None:
        if not args.json:
            print(f"\rgraded {done}/{total} new hands", end="" if done < total else "\n",
                  flush=True)  # fmt: skip

    data = build_players(args.logs, args.out, n_samples=args.samples, workers=args.workers,
                         grade=not args.no_grade, progress=progress,
                         min_decisions=args.min_decisions,
                         min_hands=args.min_hands,
                         exclude=([] if args.keep_test_players else list(TEST_PLAYERS))
                         + args.exclude)  # fmt: skip
    if args.json:
        print(json.dumps(data, indent=1))
        if args.fail_on_ungraded and data.get("ungraded"):
            raise SystemExit(1)
        return
    for p in data["players"]:
        line = f"{p['player']:>12} {p['variant']:<12} {p['hands']:>4} hands"
        net = p["base"]["net"]["value"]
        line += f"  net {net:+.2f}/hand" if net is not None else ""
        lost = p.get("first", {}).get("all", {}).get("ev_lost", {}).get("value")
        line += f"  gives up {lost:.3f}/decision" if lost is not None else ""
        print(line)
    if data.get("excluded"):
        print(f"left out {data['excluded']} hand(s) by excluded players")
    if data.get("ungraded"):
        print(f"WARNING: {data['ungraded']} hand(s) failed to grade and are left out of the "
              f"graded stats (hand ids and errors in players.json)")  # fmt: skip
    print(f"wrote {Path(args.out) / 'players.html'} and players.json")
    if args.fail_on_ungraded and data.get("ungraded"):
        raise SystemExit(1)
    if args.push:
        _push_players(Path(args.out), args.to)


def _push_players(out: Path, to: str | None) -> None:
    """Check the graded rows, then mirror them and the stats to the bucket's ``derived/``."""
    from cardsim.storage import open_store, sync_folder

    store = open_store(to)
    graded = out / "graded"
    if graded.is_dir():
        from cardsim.data.check import check_paths

        report = check_paths([graded])
        if not report.ok:
            raise SystemExit(f"not pushed: the graded rows fail the check\n{report.summary()}")
        up, stale = sync_folder(store, graded, "derived/human")
        print(f"derived/human/: {len(up)} file(s) uploaded ({report.summary()})")
        if stale:
            print(f"  {len(stale)} older object(s) there are no longer graded (left out of "
                  f"MANIFEST.sha256; nothing can delete them)")  # fmt: skip
    up, _ = sync_folder(store, out, "derived/players", names=("players.json", "players.html"))
    print(f"derived/players/: {len(up)} file(s) uploaded")


def _stop_on_sigterm() -> None:
    """Make SIGTERM stop the server as Ctrl-C does, so hands in progress are logged.

    ``docker stop`` and most process managers send SIGTERM, which would otherwise end
    the process without running the shutdown that logs unfinished hands as abandoned.
    """
    import signal
    import threading

    def _interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _interrupt)


def cmd_play_web(args: argparse.Namespace) -> None:
    """Run ``play-web``: serve the local browser game.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.variants import get_variant
    from cardsim.web.server import serve
    from cardsim.web.two_handed import WebGame
    from cardsim.web.variants import VariantGames

    _stop_on_sigterm()
    public = args.public
    factory = None
    if args.backend != "none":

        def factory(coach: CoachConfig | None = None) -> Any:
            # Shared servers keep each answer and the resent history small.
            limits = {"max_tokens": args.coach_max_tokens,
                      "max_history_turns": args.coach_history} if public else {}  # fmt: skip
            coach = coach or CoachConfig.load()
            model = args.model or (coach.model if args.backend == "anthropic" else None)
            return make_backend(args.backend, model=model, base_url=args.base_url,
                                effort=args.effort or coach.effort, **limits)  # fmt: skip

    if public:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source = _coach_source(args.coach) if factory is not None else None
    source4 = _coach_source(args.coach, "four_handed") if factory is not None else None
    for src in (source, source4):
        if src is None:
            continue
        first = src.current()  # fetch the label at startup (and log a fallback)
        print(f"coach: version {first.coach.version}"
              + (f" from Langfuse prompt version {first.prompt['version']}" if first.prompt
                 else f" (bundled; {first.reason})" if first.reason else " (bundled)"),
              flush=True)  # fmt: skip
    tracer = _tracer(args.trace if factory is not None else "off", args.state_dir,
                     args.trace_dir)  # fmt: skip
    if tracer.enabled:
        print(f"coach tracing: {args.trace}", flush=True)

    rules = _game(args.config)
    four = get_variant("four_handed").load("web_game")
    hand_log = _hand_log(args) if args.hand_log else None
    if hand_log is not None:
        print(f"hand log: {hand_log.folder} (player ids: "
              f"{'invite names' if hand_log.names else 'salted hashes'})", flush=True)  # fmt: skip
    shipper = _log_shipper(args, hand_log)

    def two_handed() -> WebGame:
        return WebGame(rules, human=args.seat, seed=args.seed, samples=args.samples,
                       backend_factory=factory, results_dir=args.results_dir,
                       coach_effort=args.effort, bot=args.bot,
                       coach_max_steps=6 if public else 8, lock_effort=public,
                       coach_source=source, tracer=tracer, hand_log=hand_log)  # fmt: skip

    def four_handed() -> Any:
        return four(seed=args.seed, samples=args.samples, bot=args.bot, bidder=args.bidder,
                    results_dir=args.results_dir, backend_factory=factory,
                    coach_effort=args.effort, coach_max_steps=6 if public else 8,
                    lock_effort=public, coach_source=source4, tracer=tracer,
                    hand_log=hand_log)  # fmt: skip

    def new_game() -> VariantGames:
        return VariantGames({"two_handed": two_handed, "four_handed": four_handed},
                            default=args.variant)  # fmt: skip

    def warm_up_all() -> None:
        get_variant("two_handed").load("warm_up")(WebGame(rules, seed=0, bot=args.bot))
        get_variant("four_handed").load("warm_up")(four(seed=0, bot=args.bot, bidder=args.bidder))

    players_dir = args.players_dir or str(Path(args.results_dir) / "players")
    if not args.public:
        games = new_game()
        try:
            serve(games, args.host, args.port, open_browser=not args.no_browser,
                  players_dir=players_dir, health=_shipping_health(args, shipper))  # fmt: skip
        finally:
            games.close_hand_log()
            _close_shipper(shipper)
            tracer.close()
        return
    from cardsim.web.hosting import CoachGuard, HostConfig, InviteFile, Invites, SessionStore

    invite_file = args.invites or os.environ.get("CARDSIM_INVITES_FILE")
    invites: Invites | InviteFile | None
    if invite_file and os.environ.get("CARDSIM_INVITES"):
        raise SystemExit("play-web --public: both an invite file and CARDSIM_INVITES are set; "
                         "use one (the file is the one you can change while it runs)")  # fmt: skip
    if invite_file:
        invites = InviteFile(invite_file)
    else:
        try:
            invites = Invites.load()
        except ValueError as exc:
            raise SystemExit(f"play-web --public: {exc}") from exc
    if invites is None:
        raise SystemExit("play-web --public needs invites: pass --invites FILE (or set "
                         "CARDSIM_INVITES_FILE) and add friends with "
                         "`cardsim invite NAME --file FILE`, or set CARDSIM_INVITES")  # fmt: skip
    store = SessionStore(new_game, max_sessions=args.max_sessions,
                         idle_seconds=60 * args.idle_minutes,
                         on_drop=lambda g: g.close_hand_log())  # fmt: skip
    coach_on = os.environ.get("COACH_ENABLED", "true").strip().lower() not in (
        "0", "false", "no", "off")  # fmt: skip
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    guard = CoachGuard(daily_budget=args.coach_daily_budget,
                       per_friend_daily=args.coach_per_friend, max_chars=args.coach_max_chars,
                       enabled=coach_on and factory is not None,
                       state_path=str(state_dir / "coach_usage.json"))  # fmt: skip
    hosting = HostConfig(invites=invites, max_hint_samples=args.max_hint_samples, coach=guard)
    print("warming up the solvers...", flush=True)
    warm_up_all()
    print(f"{len(invites.tokens)} invite(s): {', '.join(invites.tokens) or 'none yet'}", flush=True)
    if isinstance(invites, InviteFile):
        print(f"invites are read from {invites.path} as it changes "
              "(`cardsim invite NAME` adds one)", flush=True)  # fmt: skip
    print(
        f"coach: {'on' if guard.enabled else 'off'}, ${guard.daily_budget:.2f}/day, "
        f"{guard.per_friend_daily} questions per friend per day",
        flush=True,
    )
    try:
        serve(store, args.host, args.port, open_browser=False, hosting=hosting,
              results_dir=args.results_dir,
              players_dir=players_dir if args.players_public else None,
              health=_shipping_health(args, shipper))  # fmt: skip
    finally:
        store.close()
        _close_shipper(shipper)
        tracer.close()


def cmd_invite(args: argparse.Namespace) -> None:
    """Run ``invite``: add, list or revoke invites for ``play-web --public``.

    With an invite file (``--file`` or ``$CARDSIM_INVITES_FILE``) the change is made
    there and a running server picks it up at once; without one, a new ``name=token``
    entry is only printed, for ``CARDSIM_INVITES``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    """
    from cardsim.web.hosting import InviteFile, Invites, new_token

    base = (args.url or os.environ.get("CARDSIM_URL") or "http://localhost:8765").rstrip("/")
    if args.list or args.revoke:
        if not args.file:
            raise SystemExit("invite: --list and --revoke need an invite file "
                             "(--file FILE or CARDSIM_INVITES_FILE)")  # fmt: skip
        if args.name:
            raise SystemExit("invite: give a NAME to add, or --list / --revoke NAME, not both")
    elif not args.name:
        raise SystemExit("invite: give a NAME to add (or --list, or --revoke NAME)")
    if not args.file:
        token = new_token()
        Invites({args.name: token})  # validate the name
        print(f"{args.name}={token}")
        print(f"link: {base}/join/{token}")
        return
    invites = InviteFile(args.file)
    try:
        if args.list:
            names = invites.names()
            print("\n".join(names) if names else "nobody is invited yet")
        elif args.revoke:
            if invites.revoke(args.revoke):
                print(f"revoked {args.revoke}: their link and sign-in stop working now")
            else:
                print(f"{args.revoke} was not invited")
        else:
            token, new = invites.add(args.name)
            print(f"{'invited' if new else 'already invited'} {args.name}; their link:")
            print(f"{base}/join/{token}")
    except ValueError as exc:
        raise SystemExit(f"invite: {exc}") from exc


# ----------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with one subcommand per command.
    """
    p = argparse.ArgumentParser(prog="cardsim", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, config: bool = True) -> None:
        if config:
            sp.add_argument("--config", help="TOML rules file (default: standard rules)")
        sp.add_argument("--json", action="store_true", help="print JSON")

    sp = sub.add_parser("simulate", help="play hands between agents")
    common(sp)
    sp.add_argument("--n", type=int, default=1000, help="hands to play")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--agents", default="heuristic,heuristic",
                    help="comma-separated agents per seat: heuristic, rules, pimc, "
                         "random (four-handed: heuristic, pimc, random)")  # fmt: skip
    sp.add_argument("--hands", action="store_true", help="include every hand in --json output")
    sp.set_defaults(func=cmd_simulate)

    def bid_options(sp: argparse.ArgumentParser, samples: int) -> None:
        sp.add_argument("--samples", type=int, default=samples, help="worlds per decision")
        sp.add_argument("--mode", choices=("auto", "sample", "exhaustive"), default="auto")
        sp.add_argument("--pass-mode", choices=PASS_MODES, default="heuristic")
        sp.add_argument("--suit-rule", choices=SUIT_RULES, default="linear",
                        help="suit rule of the heuristic bot and dealer (strength: before "
                        "2026-12-06)")  # fmt: skip

    sp = sub.add_parser("analyze-deal", help="value every bid option for one deal")
    common(sp)
    sp.add_argument("--seed", type=int, default=0, help="deal seed (and evaluation seed)")
    sp.add_argument("--dealer", type=int, choices=(0, 1), help="dealer seat (default random)")
    sp.add_argument("--role", choices=("non_dealer", "dealer_stuck"), default="non_dealer")
    sp.add_argument("--hand", help='analyze a holding instead, e.g. "JH JD AH 9C"')
    sp.add_argument("--up", help="bidder's face-up cards (with --hand)")
    sp.add_argument("--opp-up", help="opponent's face-up cards (with --hand)")
    bid_options(sp, 400)
    sp.set_defaults(func=cmd_analyze_deal)

    sp = sub.add_parser("study", help="batch bidding study over random deals")
    common(sp)
    sp.add_argument("--n", type=int, default=1000, help="deals")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="results", help="parent directory for the run")
    sp.add_argument("--run-id", help="run folder name (default: timestamped)")
    sp.add_argument("--workers", type=int, help="processes (default: CPU count)")
    sp.add_argument("--nested-samples", type=int, default=30)
    bid_options(sp, 200)
    sp.set_defaults(func=cmd_study)

    sp = sub.add_parser("summarize", help="summarize a stored study")
    common(sp, config=False)
    sp.add_argument("run_id")
    sp.add_argument("--results-dir", default="results")
    sp.set_defaults(func=cmd_summarize)

    sp = sub.add_parser("list-runs", help="list stored studies")
    common(sp, config=False)
    sp.add_argument("--results-dir", default="results")
    sp.add_argument("--game", help="only runs of this game, e.g. four_handed_euchre")
    sp.set_defaults(func=cmd_list_runs)

    sp = sub.add_parser("dashboard", help="write an HTML dashboard of stored studies")
    common(sp, config=False)
    sp.add_argument("--results-dir", default="results")
    sp.add_argument(
        "--out",
        help="output HTML file (default: <results-dir>/dashboard.html, "
        "or dashboard_<variant>.html)",
    )
    sp.add_argument(
        "--variant",
        default="two_handed",
        choices=("two_handed", "four_handed"),
        help="whose studies to show",
    )
    sp.set_defaults(func=cmd_dashboard)

    sp = sub.add_parser("table", help="track a real hand from your seat")
    common(sp)
    sp.add_argument("action", choices=("new", "bid", "play", "reveal", "show"))
    sp.add_argument("value", nargs="?", help="bid (pass/suit) or card (e.g. JH)")
    sp.add_argument("--table", default="table.json", help="tracked-hand file")
    sp.add_argument("--seat", type=int, choices=(0, 1), help="new: your seat; reveal: owner")
    sp.add_argument("--dealer", type=int, choices=(0, 1), default=0)
    sp.add_argument("--stack", type=int, choices=(0, 1, 2, 3), help="reveal: stack index")
    sp.add_argument("--hand", help='new: your hand, e.g. "JH JD AH 9C"')
    sp.add_argument("--up", help="new: your face-up cards, in stack order")
    sp.add_argument("--opp-up", help="new: opponent's face-up cards, in stack order")
    sp.add_argument("--force", action="store_true", help="new: overwrite an existing file")
    sp.set_defaults(func=cmd_table)

    sp = sub.add_parser("advise", help="analyze your current decision in a tracked hand")
    common(sp, config=False)
    sp.add_argument("--table", default="table.json", help="tracked-hand file")
    sp.add_argument("--samples", type=int, default=200, help="worlds to sample")
    sp.add_argument("--pass-mode", choices=PASS_MODES, default="heuristic")
    sp.add_argument("--seed", type=int, default=None,
                    help="random seed (default: derived from the position, as in the web "
                         "game and the coach)")  # fmt: skip
    sp.add_argument("--worlds", choices=ADVICE_WORLDS, default=ADVICE_WORLDS[0],
                    help="card play: weight worlds by the opponent's bid (default) or "
                         "draw them uniformly")  # fmt: skip
    sp.set_defaults(func=cmd_advise)

    def coach_options(sp: argparse.ArgumentParser, default: str) -> None:
        sp.add_argument(
            "--coach",
            default=default,
            help="coach version, 'production' to follow the Langfuse label, or 'auto' "
            f"(the label when LANGFUSE_* keys are set; default {default})",
        )
        sp.add_argument(
            "--trace",
            choices=TRACE_KINDS,
            default="off",
            help="trace each question: JSONL files, Langfuse, both, or off",
        )
        sp.add_argument("--trace-dir", help="JSONL trace folder (default <state-dir>/coach_traces)")

    sp = sub.add_parser("assistant", help="chat with the LLM coach about a tracked hand")
    sp.add_argument("--variant", choices=("two_handed", "four_handed"), default="two_handed",
                    help="which game's coach (four_handed: the 4h coach line; its --coach "
                    "default is that line's default version)")  # fmt: skip
    sp.add_argument("--config", help="TOML rules file for a new hand (default: standard)")
    sp.add_argument("--table", default="table.json", help="tracked-hand file")
    sp.add_argument("--backend", choices=BACKENDS, default="anthropic",
                    help="anthropic (Claude, default Haiku) or openai (any compatible "
                    "endpoint, e.g. a local Ollama)")  # fmt: skip
    sp.add_argument("--model", help="model id (default: the coach version's / $OPENAI_MODEL)")
    sp.add_argument("--base-url", help="openai: endpoint (default $OPENAI_BASE_URL or Ollama)")
    sp.add_argument("--effort", choices=EFFORTS,
                    help="anthropic: reasoning effort (default: the coach version's)")  # fmt: skip
    coach_options(sp, DEFAULT_COACH_VERSION)
    sp.add_argument("--samples", type=int, default=200, help="worlds per advice call")
    sp.add_argument("--pass-mode", choices=PASS_MODES, default="heuristic")
    sp.add_argument("--bidder", choices=("cfr", "heuristic"), default="cfr",
                    help="four-handed: who recommends bids: the trained CFR bidder "
                         "(default) or the expected points")  # fmt: skip
    sp.add_argument("--results-dir", default="results", help="study results for stats")
    sp.add_argument("--ask", action="append", help="ask one question and exit (repeatable)")
    sp.add_argument("--quiet", action="store_true", help="hide tool-call progress")
    sp.add_argument("--state-dir", default=os.environ.get("CARDSIM_STATE_DIR", ".cardsim-state"),
                    help="where traces and their salt are kept "
                         "(default $CARDSIM_STATE_DIR or .cardsim-state)")  # fmt: skip
    sp.set_defaults(func=cmd_assistant)

    sp = sub.add_parser("play-web", help="the web app: play the bot, set up deals, dashboard")
    sp.add_argument("--config", help="TOML rules file (default: standard rules)")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--seat", type=int, choices=(0, 1), default=0,
                    help="your seat (two-handed; four-handed you sit South)")  # fmt: skip
    sp.add_argument("--variant", choices=("two_handed", "four_handed"), default="two_handed",
                    help="the variant the page opens with (the menu switches)")  # fmt: skip
    sp.add_argument("--bot", choices=("pimc", "rules", "heuristic"), default="pimc",
                    help="opponent: pimc (strongest), rules (the play guide's rules, "
                         "instant; two-handed only, four-handed uses pimc) or heuristic "
                         "(simplest)")  # fmt: skip
    sp.add_argument("--bidder", choices=("cfr", "heuristic"), default="cfr",
                    help="four-handed: bidding of the PIMC bots, the hint, the review "
                         "and the coach: the trained CFR bidder (default) or the point "
                         "count")  # fmt: skip
    sp.add_argument("--seed", type=int, help="deal seed (default random)")
    sp.add_argument("--samples", type=int, default=200, help="default worlds per hint")
    sp.add_argument("--backend", choices=(*BACKENDS, "none"), default="anthropic",
                    help="coach model provider, or none to hide the coach")  # fmt: skip
    sp.add_argument("--model", help="coach model id")
    sp.add_argument("--base-url", help="openai: endpoint")
    sp.add_argument("--effort", choices=EFFORTS,
                    help="anthropic: coach reasoning effort (default: the coach version's; "
                         "changeable in the page)")  # fmt: skip
    coach_options(sp, "auto")
    sp.add_argument(
        "--hand-log",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="log every match hand played (one JSON line per hand, for offline grading "
        "and player stats; on by default, locally too; --no-hand-log turns it off). "
        "Records carry $LANGFUSE_TRACING_ENVIRONMENT, else 'development'",
    )
    sp.add_argument("--players-dir",
                    help="folder of `cardsim players` output for the Player stats page "
                         "(default <results-dir>/players)")  # fmt: skip
    sp.add_argument("--players-public", action="store_true",
                    help="--public: also show the Player stats page (it names players; "
                         "off by default)")  # fmt: skip
    sp.add_argument("--hand-log-dir",
                    help="hand log folder (default <state-dir>/hand_logs)")  # fmt: skip
    sp.add_argument(
        "--ship-logs",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("CARDSIM_SHIP_LOGS", "").strip().lower() in ("1", "true", "yes"),
        help="upload the hand logs to object storage in the background: closed days once, "
        "today's file every 15 minutes of play and at shutdown (needs the storage extra; "
        "off by default, $CARDSIM_SHIP_LOGS=1 turns it on)",
    )
    sp.add_argument("--ship-to",
                    help="where --ship-logs uploads: s3://bucket[/prefix] or a folder "
                         "(default $CARDSIM_STORE, else s3://$BUCKET_NAME)")  # fmt: skip
    sp.add_argument("--results-dir", default="results")
    sp.add_argument("--no-browser", action="store_true", help="do not open a browser")
    sp.add_argument(
        "--public",
        action="store_true",
        help="share it: invite links only, one game per browser, capped work",
    )
    sp.add_argument(
        "--invites",
        help="--public: invite file, re-read when it changes (default "
        "$CARDSIM_INVITES_FILE; else the CARDSIM_INVITES variable)",
    )
    sp.add_argument(
        "--max-sessions", type=int, default=50, help="--public: most games kept at once"
    )
    sp.add_argument(
        "--idle-minutes", type=float, default=120, help="--public: drop a game unused this long"
    )
    sp.add_argument(
        "--max-hint-samples",
        type=int,
        default=300,
        help="--public: most worlds one hint may sample",
    )
    sp.add_argument(
        "--coach-daily-budget",
        type=float,
        default=0.30,
        help="--public: US dollars the coach may spend per day (UTC), all friends",
    )
    sp.add_argument(
        "--coach-per-friend",
        type=int,
        default=30,
        help="--public: coach questions per friend per day",
    )
    sp.add_argument(
        "--coach-max-chars", type=int, default=1000, help="--public: longest coach question"
    )
    sp.add_argument(
        "--coach-max-tokens", type=int, default=2000, help="--public: output cap per model call"
    )
    sp.add_argument(
        "--coach-history",
        type=int,
        default=6,
        help="--public: questions kept in the coach's conversation",
    )
    sp.add_argument("--state-dir", default=os.environ.get("CARDSIM_STATE_DIR", ".cardsim-state"),
                    help="where the coach's daily spending (--public) and traces are kept "
                         "(default $CARDSIM_STATE_DIR or .cardsim-state)")  # fmt: skip
    sp.set_defaults(func=cmd_play_web)

    sp = sub.add_parser("invite", help="add, list or revoke invites for play-web --public")
    sp.add_argument("name", nargs="?", help="who to invite (letters, digits, _ . -)")
    sp.add_argument("--url", help="the app's public address "
                    "(default $CARDSIM_URL or http://localhost:8765)")  # fmt: skip
    sp.add_argument("--file", default=os.environ.get("CARDSIM_INVITES_FILE"),
                    help="invite file to edit (default $CARDSIM_INVITES_FILE); without one "
                         "the new entry is only printed, for CARDSIM_INVITES")  # fmt: skip
    sp.add_argument("--list", action="store_true", help="list who is invited")
    sp.add_argument("--revoke", metavar="NAME", help="remove NAME's invite")
    sp.set_defaults(func=cmd_invite)

    sp = sub.add_parser("players", help="player stats from web hand logs (play-web --hand-log)")
    sp.add_argument("logs", nargs="+", help="hand-log .jsonl files or folders of them")
    sp.add_argument("--out", default="results/players",
                    help="output folder: players.json, players.html and graded/, the "
                         "graded hands as decision-table rows (default results/players, "
                         "shown by play-web)")  # fmt: skip
    sp.add_argument("--samples", type=int, default=200, help="worlds per graded decision")
    sp.add_argument("--workers", type=int, default=1, help="processes grading at once")
    sp.add_argument("--no-grade", action="store_true", help="base stats only (fast)")
    sp.add_argument("--min-decisions", type=int, default=MIN_DECISIONS,
                    help="fade per-decision figures on fewer decisions than this "
                         f"(default {MIN_DECISIONS})")  # fmt: skip
    sp.add_argument(
        "--min-hands",
        type=int,
        default=MIN_HANDS,
        help=f"fade per-hand figures on fewer hands than this (default {MIN_HANDS})",
    )
    sp.add_argument("--exclude", action="append", default=[], metavar="NAME",
                    help="leave NAME's hands out (any case; repeat for more)")  # fmt: skip
    sp.add_argument("--keep-test-players", action="store_true",
                    help=f"keep the test players ({', '.join(TEST_PLAYERS)}), left out by "
                         "default")  # fmt: skip
    sp.add_argument("--json", action="store_true", help="print the stats as JSON")
    sp.add_argument("--fail-on-ungraded", action="store_true",
                    help="exit 1 (after writing the page, before --push) if a hand failed "
                         "to grade")  # fmt: skip
    sp.add_argument("--push", action="store_true",
                    help="then upload the graded rows to derived/human/ and the stats to "
                         "derived/players/ in the bucket (checked first; needs the storage "
                         "extra and a key that writes derived/)")  # fmt: skip
    sp.add_argument("--to", help="with --push: s3://bucket[/prefix] or a folder (default "
                                 "$CARDSIM_STORE, else s3://$BUCKET_NAME)")  # fmt: skip
    sp.set_defaults(func=cmd_players)

    sp = sub.add_parser("data", help="hand-log storage and decision datasets")
    data_sub = sp.add_subparsers(dest="data_command", required=True)
    dp = data_sub.add_parser("check", help="check hand logs, dataset tables and cards "
                                           "against schema 1")  # fmt: skip
    dp.add_argument("paths", nargs="+",
                    help="hand-log .jsonl files, .parquet table files, card.json, or "
                         "folders of them")  # fmt: skip
    dp.add_argument("--show", type=int, default=20, help="problems to print (default 20)")
    dp.add_argument("--against", metavar="OTHER",
                    help="also compare the version's profile with OTHER's (a version folder "
                         "or profile.json), failing beyond the tolerances in "
                         "cardsim.data.profile.TOLERANCES")  # fmt: skip
    dp.set_defaults(func=cmd_data_check)
    dp = data_sub.add_parser("profile", help="statistical profile of a dataset version "
                                             "(profile.json)")  # fmt: skip
    dp.add_argument("folder", help="the version folder")
    dp.add_argument("--out", help="write the profile here (default: the folder's "
                                  "profile.json, if it has none)")  # fmt: skip
    dp.add_argument("--json", action="store_true", help="print the profile as JSON")
    dp.set_defaults(func=cmd_data_profile)
    dp = data_sub.add_parser("generate", help="play and label self-play deals into a dataset "
                                              "version (resumable)")  # fmt: skip
    dp.add_argument("--dataset", default="2h-mix", help="dataset name (default 2h-mix)")
    dp.add_argument("--version", required=True, help="version, e.g. v1 (immutable once assembled)")
    dp.add_argument("--seeds", required=True,
                    help="deal seeds A:B (B excluded); generation starts at 1000000")  # fmt: skip
    dp.add_argument("--workers", type=int, default=1, help="worker processes (default 1)")
    dp.add_argument("--out", default="results/datasets",
                    help="datasets folder (default results/datasets)")  # fmt: skip
    dp.add_argument("--worlds-n", type=int, default=100, help="worlds per play label (100)")
    dp.add_argument("--worlds", choices=("bid", "uniform"), default="bid",
                    help="world weighting of the labels (default bid)")  # fmt: skip
    dp.add_argument("--ref-worlds", type=int, default=400,
                    help="worlds per reference label on test (400; 0 for none)")  # fmt: skip
    dp.add_argument("--epsilon", type=float, default=0.1, help="random card plays (0.1)")
    dp.add_argument("--chunk", type=int, default=200, help="deals per chunk (200)")
    dp.add_argument("--bid-worlds", type=int, default=0,
                    help="worlds per bid label (0, the default: bids unlabelled)")  # fmt: skip
    dp.add_argument("--bid-pass-mode", choices=("heuristic", "omniscient", "nested"),
                    default="heuristic",
                    help="how a bid label values a pass (heuristic)")  # fmt: skip
    dp.add_argument("--reuse", metavar="VERSION",
                    help="reuse this version's finished chunks for the same seeds, adding "
                         "bid labels only (same play config)")  # fmt: skip
    dp.add_argument("--parent", help="the version this one extends, e.g. 2h-mix/v1")
    dp.add_argument("--no-assemble", action="store_true", help="only play the chunks")
    dp.set_defaults(func=cmd_data_generate)
    dp = data_sub.add_parser("assemble", help="turn a version's finished chunks into its tables")
    dp.add_argument("folder", help="the version folder, e.g. results/datasets/2h-mix/v1")
    dp.add_argument("--parent", help="the version this one extends")
    dp.set_defaults(func=cmd_data_assemble)
    dp = data_sub.add_parser("push", help="upload an assembled dataset version to the bucket "
                                          "(generated/<dataset>/<version>/)")  # fmt: skip
    dp.add_argument("folder", help="the version folder")
    dp.add_argument("--to", help="s3://bucket[/prefix] or a folder (default $CARDSIM_STORE, "
                                 "else s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument(
        "--skip-check",
        action="store_true",
        help="push without running data check first (recorded in push.json)",
    )
    dp.set_defaults(func=cmd_data_push)
    dp = data_sub.add_parser("forget", help="delete one person's hands everywhere: raw/ (and "
                                            "old versions), derived/, local copies")  # fmt: skip
    dp.add_argument("name", help="the player's name in the hand logs (any case)")
    dp.add_argument("--from", dest="source",
                    help="s3://bucket[/prefix] or a folder (default $CARDSIM_STORE, else "
                         "s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument("--local", action="append",
                    help="local file or folder to redact too (repeat; default data/mirror, "
                         "results/players and the local app's hand logs and coach "
                         "traces where they exist)")  # fmt: skip
    dp.add_argument("--local-only", action="store_true", help="leave the bucket alone")
    dp.add_argument("--apply", action="store_true",
                    help="do it (default: a dry run); needs a key that can delete (the "
                         "owner's aws login) and CARDSIM_FORGET_SALT")  # fmt: skip
    dp.set_defaults(func=cmd_data_forget)
    dp = data_sub.add_parser("redact", help="drop one person's hands and coach traces "
                                            "(the Fly volume, before data forget)")  # fmt: skip
    dp.add_argument("paths", nargs="*",
                    help="hand-log or coach-trace files or folders (default "
                         "$CARDSIM_STATE_DIR/hand_logs and coach_traces)")  # fmt: skip
    dp.add_argument("--player", required=True, help="the player's name (any case)")
    dp.add_argument("--apply", action="store_true", help="write the changes (default: dry run)")
    dp.set_defaults(func=cmd_data_redact)
    dp = data_sub.add_parser("pull", help="mirror the bucket's raw/ (or a derived/ folder, "
                                          "verified) to a folder")  # fmt: skip
    dp.add_argument("--from", dest="source",
                    help="s3://bucket[/prefix] or a folder (default $CARDSIM_STORE, else "
                         "s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument("--to", default="data/mirror", help="mirror folder (default data/mirror)")
    dp.add_argument("--prefix", default="raw/",
                    help="what to copy (default raw/); a derived/... folder, e.g. "
                         "derived/human, is checked file by file against its "
                         "MANIFEST.sha256")  # fmt: skip
    dp.set_defaults(func=cmd_data_pull)
    dp = data_sub.add_parser(
        "ship-dev",
        help="upload the local app's development hand logs to raw/.../env=development/",
    )
    dp.add_argument("--from", dest="source",
                    help="hand-log folder (default $CARDSIM_STATE_DIR/hand_logs, else "
                         ".cardsim-state/hand_logs)")  # fmt: skip
    dp.add_argument("--to", help="s3://bucket[/prefix] or a folder (default $CARDSIM_STORE, "
                                 "else s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument("--dry-run", action="store_true", help="say what would go up; upload nothing")
    dp.set_defaults(func=cmd_data_ship_dev)
    dp = data_sub.add_parser("status", help="check the hand-log shipper's heartbeat; exit 1 "
                                            "if shipping is failing or stale")  # fmt: skip
    dp.add_argument("--from", dest="source",
                    help="s3://bucket[/prefix] or a folder (default $CARDSIM_STORE, else "
                         "s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument("--env", default="production", help="environment (default production)")
    dp.add_argument("--url", default=os.environ.get("CARDSIM_APP_URL") or None,
                    help="also ask the app (its /healthz?deep=1) whether it ships and when "
                         "its last hand was; wakes a suspended machine (default "
                         "$CARDSIM_APP_URL)")  # fmt: skip
    dp.add_argument("--slack-minutes", type=float, default=30.0,
                    help="leeway for clocks and pass times (default 30)")  # fmt: skip
    dp.set_defaults(func=cmd_data_status)
    dp = data_sub.add_parser("restore", help="rebuild a hand-log folder from the bucket or a "
                                             "pulled mirror")  # fmt: skip
    dp.add_argument("--from", dest="source",
                    help="s3://bucket[/prefix] or a mirror folder (default $CARDSIM_STORE, "
                         "else s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument("--to", required=True, help="folder for the YYYY-MM-DD.jsonl files")
    dp.add_argument("--env", default="production", help="environment (default production)")
    dp.add_argument("--day", help="only this day (YYYY-MM-DD)")
    dp.set_defaults(func=cmd_data_restore)
    dp = data_sub.add_parser(
        "restore-drill",
        help="restore every day to a temp folder and compare its SHA-256 with the volume's",
    )
    dp.add_argument("--from", dest="source",
                    help="s3://bucket[/prefix] or a mirror folder (default $CARDSIM_STORE, "
                         "else s3://$BUCKET_NAME)")  # fmt: skip
    dp.add_argument("--against", required=True,
                    help="the source of truth: a hand-log folder copied from the volume, or "
                         "a sha256sum listing of /data/hand_logs/*.jsonl")  # fmt: skip
    dp.add_argument("--env", default="production", help="environment (default production)")
    dp.add_argument("-v", "--verbose", action="store_true", help="list matching days too")
    dp.set_defaults(func=cmd_data_restore_drill)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``cardsim`` script.

    Parameters
    ----------
    argv : Sequence of str, optional
        Arguments (default: ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    args.func(args)
