"""Command-line entry point. Everything is offline unless --vision is explicit."""
import argparse
from functools import partial
from datetime import datetime
import json
from pathlib import Path
import sys

import imageio_ffmpeg

from .environment import Lab
from .policies import Rules, fit
from .report import write_report
from .runner import episode, summarize
from .tasks import tasks
from . import vision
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
    providers = parser.add_mutually_exclusive_group()
    providers.add_argument("--vision", action="store_true", help="Paired calls with CUTCHECK_* credentials")
    providers.add_argument("--modelscope", action="store_true",
                           help="Paired hosted Qwen runs, asks for a token in the terminal")
    providers.add_argument("--qwen-gpu", action="store_true",
                           help="Download and run Qwen3-VL-2B in a GPU Notebook")
    parser.add_argument("--hide-motion", action="store_true",
                        help="Withhold the numeric motion score from both Qwen policies")
    parser.add_argument("--max-calls", type=int, help="Reject a hosted plan exceeding this many requests")
    parser.add_argument("--portable", action="store_true", help="Embed media and SRT in one HTML report")
    opts = parser.parse_args(argv)
    if opts.challenge is not None and not opts.frozen:
        parser.error("--challenge requires --frozen")
    use_model = opts.vision or opts.modelscope or opts.qwen_gpu
    if use_model and not opts.case:
        parser.error("Choose one or more --case IDs for model evaluation.")
    if opts.hide_motion and not (opts.modelscope or opts.qwen_gpu):
        parser.error("--hide-motion requires --modelscope or --qwen-gpu")
    if opts.max_calls is not None and not (opts.vision or opts.modelscope):
        parser.error("--max-calls requires --vision or --modelscope")
    cohort = list(tasks("test", opts.challenge))
    selected = set(opts.case or [t.case_id for t in cohort])
    unknown = selected - {t.case_id for t in cohort}
    if unknown:
        parser.error("Unknown case ID(s): " + ", ".join(sorted(unknown)))
    cohort = [t for t in cohort if t.case_id in selected]
    limit = len(cohort) * 2 * (opts.budget + 1)
    if opts.modelscope and opts.max_calls is None:
        parser.error(f"ModelScope plan needs --max-calls {limit}. For ONE request use python -m cutcheck.modelscope")
    if opts.max_calls is not None and opts.max_calls < limit:
        parser.error(f"Plan requires up to {limit} calls, exceeds --max-calls. No request sent.")

    out = opts.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists():
        parser.error("Output exists. Pick a new --out or omit the option.")
    if opts.frozen and not opts.frozen.is_file():
        parser.error("Missing frozen rules file")
    choose_fn = model = provider = None
    if use_model:
        print(f"Maximum model decisions: {limit}", flush=True)
        try:
            if opts.modelscope:
                from .modelscope import prompt_token
                model, provider = vision.MS_MODEL, "modelscope-api"
                settings = (vision.MS_BASE + "/chat/completions", model, prompt_token())
                choose_fn = partial(vision.request_decision, settings, hide_motion=opts.hide_motion)
            elif opts.qwen_gpu:
                from . import qwen_gpu
                model, provider = qwen_gpu.MODEL_ID, "modelscope-gpu"
                choose_fn = partial(qwen_gpu.load(), hide_motion=opts.hide_motion)
            else:
                settings = _settings()
                model, provider = settings[1], "compatible-api"
                choose_fn = partial(vision.request_decision, settings)
        except (VisionError, ValueError) as exc:
            parser.error(str(exc))
    out.mkdir(parents=True)
    lab = Lab(out)
    print("Loading frozen policies..." if opts.frozen else
          "Selecting checks on dev/val (offline)...", flush=True)
    greedy_history, history = select_rules(lab, opts.frozen)
    greedy = Rules(**greedy_history[-1]["after"])
    tuned = Rules(**history[-1]["after"])
    methods = {"blind": None, "naive": Rules(), "greedy": greedy, "tuned": tuned}
    if use_model:
        methods.update(vision=None, vision_skill=tuned)
    rows = []
    with (out / "traces.jsonl").open("x", encoding="utf-8") as stream:
        for name, rules in methods.items():
            print(f"Evaluating {name} on {len(cohort)} cases...", flush=True)
            for task in cohort:
                row = episode(lab, task, name, rules, opts.budget, choose_fn=choose_fn)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if row["error"]:
                    print("Stopped on model error:", row["error"], file=sys.stderr)
                    break
            if rows[-1]["error"]:
                break

    summary = dict(
        experiment="cutcheck-v1", budget=opts.budget, selection_budget=2,
        challenge_seed=opts.challenge, frozen=bool(opts.frozen),
        dev_total=len(list(tasks("dev"))), val_total=len(list(tasks("val"))),
        cases=[t.case_id for t in cohort],
        history=history, greedy_history=greedy_history, skill=tuned.to_text(),
        scores=summarize(rows), python=sys.version.split()[0],
        ffmpeg=imageio_ffmpeg.get_ffmpeg_version(),
        model=model,
    )
    if use_model:
        decisions = [step for row in rows for step in row["steps"] if "decision_seconds" in step]
        summary.update(provider=provider, hide_motion=opts.hide_motion, decision_limit=limit,
                       decisions_attempted=len(decisions),
                       complete=not any(r["error"] for r in rows),
                       tokens_reported=sum(s["usage"].get("total_tokens", 0) for s in decisions)
                       if any("total_tokens" in s["usage"] for s in decisions) else None,
                       decisions_with_token_counts=sum("total_tokens" in s["usage"] for s in decisions))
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
