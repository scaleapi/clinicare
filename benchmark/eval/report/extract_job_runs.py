"""Build, or append Harbor job dirs to, the per-run verdict/confidence table.

One row per (system, task). This is the `--preds` input of label_circularity.py. It reads the
Harbor trial layout: report.md sits in verifier/ and process grading is in its own process.json
(grades_detail carries `process_skipped` because it is graded post-hoc).

  true_label          grades_detail.json:ground_truth_label. A trial with no grading files (a run
                      that wrote no report) takes it from the existing table, an earlier --job,
                      or --cohort, in that order. Gold is a property of the task,
                      so it must not vary by system; verified equal on every overlapping task.
  predicted_label     grades_detail.json:agent_label. Blank when the run produced no report --
                      no verdict was emitted, so it cannot match the reference and scores as
                      incorrect, which is the intended treatment for a run that ignored the
                      output instruction.
  prediction_confidence  the `## Confidence: N%` line, /100. 0 for a run with no report at all
                      (nothing was stated, and 0 routes it to review first). Blank when a
                      report exists but states no confidence -- that is a different fact and
                      the published table already distinguishes them.
  has_process_defect  1 if any MUST-NOT (negative-weight) criterion in process.json was graded
                      "met"; 0 when the trial has no process grading, matching the scorer.

    python benchmark/eval/report/extract_job_runs.py \
        --job claude-opus5=<job dir> --job codex-gpt55=<job dir> ... \
        --out full750_verdict_confidence.csv

Pass --cohort <full750.csv> when building a table from nothing: without it, a no-report trial in
the first job has no label to fall back on and the script stops. With --table, the new rows are appended to an existing table and checked against its labels. The
arm names must be the agent_system keys label_circularity.py expects (its FAMILY table). The
table carries task ids: keep it outside the repo.
"""

import argparse
import collections
import csv
import json
import os
import re
import sys

CONF_RE = re.compile(r"^ *#{1,4} *confidence *: *([0-9]+(?:\.[0-9]+)?) *%", re.I)
COLS = [
    "agent_system",
    "task_id",
    "true_label",
    "predicted_label",
    "prediction_confidence",
    "has_process_defect",
]


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh) or {}
    except Exception:
        return {}


def sprung(graded):
    """1 if any negative-weight criterion was graded met."""
    return int(
        any(
            str(c.get("weight", "")).strip().startswith("-")
            and str(c.get("grade", "")).strip().lower() == "met"
            for c in graded
        )
    )


def confidence(report_path):
    """(value_or_None, report_exists)."""
    if not os.path.exists(report_path):
        return None, False
    for line in open(report_path, errors="ignore"):
        m = CONF_RE.match(line)
        if m:
            return min(max(float(m.group(1)) / 100.0, 0.0), 1.0), True
    return None, True


def extract(arm, job_dir, gold, cohort=None):
    rows, stats = [], collections.Counter()
    trials = sorted(
        t for t in os.listdir(job_dir) if "__" in t and os.path.isdir(os.path.join(job_dir, t))
    )
    for trial in trials:
        v = os.path.join(job_dir, trial, "verifier")
        gd = read_json(os.path.join(v, "grades_detail.json"))
        task = gd.get("task_id") or trial.rsplit("__", 1)[0]
        # A run with no report leaves only reward.json, so its label has to come from elsewhere:
        # the table, an earlier --job in this invocation, or the cohort file.
        truth = gd.get("ground_truth_label") or gold.get(task) or (cohort or {}).get(task)
        if truth is None:
            sys.exit(
                f"{arm}/{task}: no reference label in the trial (it wrote no grading files), in "
                "the table or in an earlier --job; pass --cohort <full750.csv> to supply it"
            )
        if (
            gd.get("ground_truth_label")
            and gold.get(task)
            and gd["ground_truth_label"] != gold[task]
        ):
            sys.exit(
                f"{arm}/{task}: gold disagrees with the table "
                f"({gd['ground_truth_label']} vs {gold[task]})"
            )
        conf, has_report = confidence(os.path.join(v, "report.md"))
        stats["no_report"] += not has_report
        stats["report_no_conf"] += has_report and conf is None
        graded = read_json(os.path.join(v, "process.json")).get("graded") or []
        stats["no_process"] += not graded
        rows.append(
            {
                "agent_system": arm,
                "task_id": task,
                "true_label": truth,
                "predicted_label": gd.get("agent_label") or "",
                # no report -> 0 (per above); report without a stated value -> blank
                "prediction_confidence": (
                    "0" if not has_report else ("" if conf is None else f"{conf:g}")
                ),
                "has_process_defect": sprung(graded) if graded else 0,
            }
        )
    return rows, stats


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--table", help="existing table; new rows are appended to it")
    ap.add_argument("--job", action="append", required=True, metavar="ARM=DIR")
    ap.add_argument(
        "--cohort",
        metavar="full750.csv",
        help="cohort file (task_id, expected_label); used only for trials that stored no label",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cohort = {}
    if a.cohort:
        with open(a.cohort, newline="") as f:
            cohort = {
                r["task_id"]: r["expected_label"].strip().upper() for r in csv.DictReader(f)
            }

    existing = list(csv.DictReader(open(a.table))) if a.table else []
    gold = {r["task_id"]: r["true_label"] for r in existing}
    have = {r["agent_system"] for r in existing}
    tasks = set(gold)

    new = []
    for spec in a.job:
        if "=" not in spec:
            sys.exit(f"--job expects ARM=DIR, got {spec!r}")
        arm, d = spec.split("=", 1)
        if arm in have:
            sys.exit(
                f"{arm} is already in the table, or was passed twice in this invocation; "
                "pick another name or drop it first"
            )
        # Register immediately, not just from the on-disk table: two --job specs sharing one arm
        # name would otherwise both clear the check and be appended under that single name, where
        # every downstream script counts them as independent observations of the same system.
        have.add(arm)
        rows, st = extract(arm, d, gold, cohort)
        got = {r["task_id"] for r in rows}
        # Without --table the first arm defines the task set and the labels; every later arm is
        # then checked against them inside extract(), the same way a table's labels are.
        tasks = tasks or got
        for r in rows:
            gold.setdefault(r["task_id"], r["true_label"])
        print(
            f"{arm:26} {len(rows)} trials | missing tasks {len(tasks - got)} | "
            f"extra {len(got - tasks)} | no report {st['no_report']} | "
            f"report w/o confidence {st['report_no_conf']} | no process grading {st['no_process']}"
        )
        new += rows

    # Downstream joins assume exactly one row per (system, task). Nothing here can currently
    # violate that after the guard above, but the failure is silent when it happens -- duplicated
    # rows inflate a system's apparent sample size rather than erroring -- so assert it on the way
    # out instead of trusting that every future edit preserves the invariant.
    dupes = [
        key
        for key, n in collections.Counter(
            (r["agent_system"], r["task_id"]) for r in existing + new
        ).items()
        if n > 1
    ]
    if dupes:
        shown = ", ".join(f"{s}/{t}" for s, t in dupes[:5])
        sys.exit(
            f"refusing to write: {len(dupes)} duplicate (system, task) rows, e.g. {shown}. "
            "Downstream scripts would count these as independent observations."
        )

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(existing)
        w.writerows(new)
    print(
        f"\n{len(existing)} existing + {len(new)} new = {len(existing) + len(new)} rows -> {a.out}"
    )


if __name__ == "__main__":
    main()
