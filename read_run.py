"""
Usage:  uv run python read_run.py [path/to/run.jsonl] [--event EVENT]

Shows a human-readable summary of a GEPA run log.
If no path given, uses the most recent file in runs/.

Options:
  --event generate|judge|rewrite|report   Show only that event type.
  --event candidates                      Shorthand: show report candidates table.
"""

import json
import sys
from pathlib import Path


def latest_run() -> Path:
    files = sorted(Path("runs").glob("run_*.jsonl"))
    if not files:
        sys.exit("No run files found in runs/")
    return files[-1]


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def show_generate(r: dict) -> None:
    print(f"  prompt  : {r['prompt']!r}")
    print(f"  input   : {r['input']}")
    print(f"  output  : {r['output'][:120]!r}{'...' if len(r['output']) > 120 else ''}")


def show_judge(r: dict) -> None:
    print(f"  metric  : {r['metric_name']}")
    print(f"  input   : {r['input']}")
    print(f"  output  : {r['actual_output'][:80]!r}{'...' if r['actual_output'] and len(r['actual_output']) > 80 else ''}")
    print(f"  score   : {r['score']}")
    print(f"  reason  : {(r['reason'] or '')[:200]}")


def show_rewrite(r: dict) -> None:
    changed = r.get("changed", True)
    print(f"  changed : {changed}")
    print(f"  before  : {r['prompt_before']!r}")
    print(f"  after   : {r['prompt_after']!r}")
    fb = r.get("feedback", "")
    lines = [chunk for chunk in fb.split("\n---\n") if chunk.strip()]
    print(f"  feedback ({len(lines)} reasons):")
    for i, line in enumerate(lines, 1):
        print(f"    [{i}] {line[:160].strip()}")


def show_report(r: dict) -> None:
    print(f"  best    : {r['best_id']}")
    print()
    print(f"  {'ID':8}  {'PARENT':8}  {'STATUS':10}  {'MEAN':6}  PROMPT")
    print(f"  {'-'*8}  {'-'*8}  {'-'*10}  {'-'*6}  {'-'*40}")
    for c in r["candidates"]:
        mean = f"{c['pareto_mean']:.4f}" if c["pareto_mean"] is not None else "  n/a "
        parent = c["parent_id"] or "  root"
        print(f"  {c['id']:8}  {parent:8}  {c['status']:10}  {mean}  {c['prompt']!r}")
    if r["accepted_iterations"]:
        print()
        print("  Accepted iterations:")
        for it in r["accepted_iterations"]:
            print(f"    {it['parent_id']} -> {it['child_id']}  "
                  f"{it['score_before']:.4f} -> {it['score_after']:.4f}  "
                  f"(delta {it['delta']:+.4f})")
    else:
        print()
        print("  No iterations were accepted (root prompt was best).")


def main() -> None:
    args = sys.argv[1:]

    filter_event = None
    if "--event" in args:
        idx = args.index("--event")
        filter_event = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    path = Path(args[0]) if args else latest_run()
    records = load(path)

    print(f"Run: {path}  ({len(records)} events)\n")

    counts = {}
    for r in records:
        counts[r["event"]] = counts.get(r["event"], 0) + 1
    print("Event counts: " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    print()

    if filter_event == "candidates":
        for r in records:
            if r["event"] == "report":
                show_report(r)
        return

    for i, r in enumerate(records):
        evt = r["event"]
        if filter_event and evt != filter_event:
            continue
        print(f"[{i+1:03d}] {evt.upper()}")
        if evt == "generate":
            show_generate(r)
        elif evt == "judge":
            show_judge(r)
        elif evt == "rewrite":
            show_rewrite(r)
        elif evt == "report":
            show_report(r)
        print()


if __name__ == "__main__":
    main()
