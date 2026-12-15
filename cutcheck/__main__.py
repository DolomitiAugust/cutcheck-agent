"""Command-line entry point. Everything is offline unless --vision is explicit."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import imageio_ffmpeg

from .environment import Lab
from .policies import Rules, fit
from .report import write_report
from .runner import episode, summarize
from .tasks import tasks
from .vision import VisionError, _settings


def select_rules(lab, saved):
    if saved:
        record = json.loads(saved.read_text(encoding="utf-8"))
        return record["greedy_history"], record["history"]

    # Policies never see the labels. Only the outer optimization reads feedback.
    evaluated = {}

    def evaluate(rules, split):
        if split not in ("dev", "val"):
            raise ValueError("No test feedback in selection")
        key = (rules, split)
        if key not in evaluated:
            evaluated[key] = [episode(lab, t, "tuned", rules) for t in tasks(split)]
        return evaluated[key]

    _, greedy = fit(evaluate, guard=False)
    _, guarded = fit(evaluate, guard=True)
    return greedy, guarded


def main(argv=None):
    parser = argparse.ArgumentParser(description="CutCheck synthetic video repair lab")
    parser.add_argument("--out", type=Path, help="New output folder (never overwritten)")
    parser.add_argument("--case", action="append", help="Test ID, repeatable")
    parser.add_argument("--budget", type=int, choices=range(0, 5), default=2,
                        help="Test edit budget only. Selection always uses two.")
    parser.add_argument("--frozen", type=Path, help="Load a previous summary.json instead of fitting")
    parser.add_argument("--challenge", type=int, help="New stress cohort with this seed, requires --frozen")
    parser.add_argument("--vision", action="store_true", help="Opt in to paired model API calls")
    parser.add_argument("--portable", action="store_true", help="Embed media and SRT in one HTML report")
    opts = parser.parse_args(argv)
    if opts.challenge is not None and not opts.frozen:
        parser.error("--challenge requires --frozen")
    if opts.vision:
        if not opts.case:
            parser.error("With --vision specify one or more --case IDs to bound API cost.")
        try:
            _settings()
        except VisionError as exc:
            parser.error(str(exc))
    cohort = list(tasks("test", opts.challenge))
    selected = set(opts.case or [t.case_id for t in cohort])
    unknown = selected - {t.case_id for t in cohort}
    if unknown:
        parser.error("Unknown case ID(s): " + ", ".join(sorted(unknown)))
    cohort = [t for t in cohort if t.case_id in selected]

    out = opts.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists():
        parser.error("Output exists. Pick a new --out or omit the option.")
    out.mkdir(parents=True)
    lab = Lab(out)
    print("Loading frozen policies..." if opts.frozen else
          "Selecting checks on dev/val (offline)...", flush=True)
    greedy_history, history = select_rules(lab, opts.frozen)
    greedy = Rules(**greedy_history[-1]["after"])
    tuned = Rules(**history[-1]["after"])
    methods = {"blind": None, "naive": Rules(), "greedy": greedy, "tuned": tuned}
    if opts.vision:
        methods.update(vision=None, vision_skill=tuned)
        print("Maximum API calls:", len(cohort) * 2 * (opts.budget + 1), flush=True)
    rows = []
    with (out / "traces.jsonl").open("x", encoding="utf-8") as stream:
        for name, rules in methods.items():
            print(f"Evaluating {name} on {len(cohort)} cases...", flush=True)
            for task in cohort:
                row = episode(lab, task, name, rules, opts.budget)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()

    summary = dict(
        experiment="cutcheck-v1", budget=opts.budget, selection_budget=2,
        challenge_seed=opts.challenge, frozen=bool(opts.frozen),
        dev_total=len(list(tasks("dev"))), val_total=len(list(tasks("val"))),
        cases=[t.case_id for t in cohort],
        history=history, greedy_history=greedy_history, skill=tuned.to_text(),
        scores=summarize(rows), python=sys.version.split()[0],
        ffmpeg=imageio_ffmpeg.get_ffmpeg_version(),
        model=os.environ["CUTCHECK_MODEL"] if opts.vision else None,
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(out, rows, summary, portable=opts.portable)
    for s in summary["scores"]:
        print(f"{s['policy']:13} {s['passed']}/{s['total']} passed | "
              f"{s['false_edits']}/{s['clean']} clean cases edited | "
              f"{s['edits']} edits | {s['failures_api']} API errors")
    print("Report:", (out / "report.html").resolve())
    return 1 if any(r["error"] for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
