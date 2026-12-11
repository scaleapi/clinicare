"""The leaderboard tables that need more than one pass over the runs: per-scenario accuracy, and the
headline metrics under two sets of reference labels side by side.

`score_clinicare.py` owns the per-system table and `paired_tests.py` the pairwise statistics. This
script adds the two views neither of them prints, from the same loaded trials and the same metric
code (`score_clinicare.load_trial` and `score_trials`), so no number here has a second definition.

    # one job dir per system, scored on the labels each job ran with
    uv run python benchmark/eval/report/paper_tables.py 'jobs/full750-*' --out tables/

    # the same runs under the original and the corrected cohort, side by side
    uv run python benchmark/eval/report/paper_tables.py 'jobs/full750-*' --out tables/ \
        --cohort original=/path/to/clinicare-cohort/full750.csv \
        --cohort corrected=/path/to/clinicare-cohort-v2/full750.csv

A cohort file is the bundle's full750.csv. It changes only what counts as correct: the agent's verdict, report and process grades are
read from the runs as they are (see CLINICARE_GOLD_CSV in score_clinicare.py for the rule). The LAST
`--cohort` is the one the per-scenario table and the summary use.

Written to --out:

    leaderboard_<name>.csv   one row per system on that cohort: n, accuracy, macro-F1, defect-free
                             accuracy, defect gap, overcommitment, overabstention, ECE, and per-class
                             precision, recall and F1
    label_versions.csv       with two or more cohorts: the headline metrics on each, per system
    per_scenario.csv         accuracy (%) by scenario and system, scenarios ordered from the hardest,
                             with the mean across systems and the number of cases
    summary.txt              the ranges and correlations the text quotes: the spread of each headline
                             metric across systems, mean recall per reference class, and how far the
                             accuracy ranking moves between cohorts

Only cases present in every job are used, as in paired_tests.py, so each column is over the same cases.

Tests: benchmark/eval/tests/test_paper_tables.py (synthetic jobs, no patient data).
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import os
import statistics as st
import sys

from clinicare_core.paths import bootstrap

bootstrap(__file__, "report")
from paired_tests import disambiguate_labels, load_system, pearson, spearman  # noqa: E402
from score_clinicare import (  # noqa: E402
    CLASSES,
    SHORT,
    amb_no_rule_scenarios,
    read_cohort,
    rereference,
    score_trials,
)

HEADLINE = [
    ("acc", "accuracy (%)"),
    ("macro_f1", "macro-F1"),
    ("trap_adj", "defect-free accuracy (%)"),
    ("trap_gap", "defect gap (points)"),
    ("over_com", "overcommitment (%)"),
    ("over_abs", "overabstention (%)"),
]
AS_RUN = "as-run"


def on_cohort(systems: list[dict], tasks: list[str], cohort: dict | None) -> list[dict]:
    """Each system's trials over `tasks`, re-referenced to `cohort` (None keeps the frozen labels)."""
    out = []
    for s in systems:
        trials = {}
        for k in tasks:
            t = copy.copy(s["trials"][k])
            if cohort is not None:
                rereference(t, k, cohort)
            trials[k] = t
        out.append({"label": s["label"], "job": s["job"], "trials": trials})
    return out


def leaderboard(systems: list[dict], norule: set[str]) -> list[dict]:
    rows = []
    for s in systems:
        trials = list(s["trials"].values())
        rows.append(score_trials(s["label"], s["job"], trials, len(trials), norule))
    return rows


def per_scenario(systems: list[dict]) -> tuple[list[str], dict[str, dict]]:
    """-> (scenarios from the lowest mean accuracy, {scenario: {n, mean, by_label}}).

    Ordered by the number of correct runs summed over systems, which is the mean without the
    rounding; ties keep scenario-id order so the table is stable from run to run.
    """
    tasks_by_scn: dict[str, list[str]] = {}
    for k, t in systems[0]["trials"].items():
        tasks_by_scn.setdefault(t.get("scenario") or "(unknown)", []).append(k)
    table = {}
    for scn, ks in tasks_by_scn.items():
        correct = {s["label"]: sum(s["trials"][k]["score"] for k in ks) for s in systems}
        table[scn] = {
            "n": len(ks),
            "correct": sum(correct.values()),
            "by_label": {lab: 100 * c / len(ks) for lab, c in correct.items()},
            "mean": 100 * sum(correct.values()) / (len(ks) * len(systems)),
        }
    order = sorted(table, key=lambda scn: (table[scn]["correct"] / table[scn]["n"], scn))
    return order, table


def _fmt(v, nd: int = 1) -> str:
    return "" if v is None else f"{v:.{nd}f}"


def _corr(v: float | None) -> str:
    """A correlation is undefined when one side has no spread (two tied systems, say)."""
    return "n/a" if v is None else f"{v:.2f}"


def write_leaderboard(path: str, rows: list[dict]) -> None:
    cols = ["label", "n", "acc", "macro_f1", "trap_adj", "trap_gap", "over_com", "over_abs", "ece"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            cols
            + ["n_defer", "n_defn"]
            + [f"{m}_{SHORT[c]}" for m in ("prec", "recall", "f1") for c in CLASSES]
        )
        for r in rows:
            rec = {
                c: (r["per"][c][0] / r["per"][c][1] if r["per"][c][1] else None) for c in CLASSES
            }
            w.writerow(
                [r["label"], r["n"]]
                + [_fmt(r[k], 3 if k in ("macro_f1", "ece") else 1) for k in cols[2:]]
                + [r["n_defer"], r["n_defn"]]
                + [_fmt(r["prec"][c], 3) for c in CLASSES]
                + [_fmt(rec[c], 3) for c in CLASSES]
                + [_fmt(r["f1"][c], 3) for c in CLASSES]
            )


def write_label_versions(path: str, boards: dict[str, list[dict]]) -> None:
    names = list(boards)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + [f"{k}_{name}" for k, _ in HEADLINE for name in names])
        for i, r in enumerate(boards[names[0]]):
            w.writerow(
                [r["label"]]
                + [
                    _fmt(boards[name][i][k], 3 if k == "macro_f1" else 1)
                    for k, _ in HEADLINE
                    for name in names
                ]
            )


def write_per_scenario(path: str, systems: list[dict], order: list[str], table: dict) -> None:
    labels = [s["label"] for s in systems]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "n_cases", "mean"] + labels)
        for scn in order:
            row = table[scn]
            w.writerow(
                [scn, row["n"], _fmt(row["mean"])] + [_fmt(row["by_label"][lab]) for lab in labels]
            )


def summary(boards: dict[str, list[dict]], order: list[str], table: dict, n_tasks: int) -> str:
    names = list(boards)
    last = boards[names[-1]]
    lines = [f"{len(last)} systems, {n_tasks} cases common to all of them", ""]
    for name in names:
        rows = boards[name]
        lines.append(
            f"[{name}] reference labels: "
            + ", ".join(f"{SHORT[c]} {rows[0]['per'][c][1]}" for c in CLASSES)
            + f"; deferral {rows[0]['n_defer']}, definitive {rows[0]['n_defn']}"
        )
        for k, title in HEADLINE:
            vals = [r[k] for r in rows if r[k] is not None]
            nd = 3 if k == "macro_f1" else 1
            # empty when no system has the metric, e.g. overcommitment with no deferral cases
            bounds = f"{min(vals):.{nd}f} to {max(vals):.{nd}f}" if vals else "n/a"
            lines.append(f"  {title:26s} {bounds}")
        for c in CLASSES:
            rec = [100 * r["per"][c][0] / r["per"][c][1] for r in rows if r["per"][c][1]]
            if rec:
                lines.append(
                    f"  recall {SHORT[c]:5s} mean {st.mean(rec):.1f}, lowest {min(rec):.1f} "
                    f"(n={rows[0]['per'][c][1]})"
                )
        gap = [r["trap_gap"] for r in rows]
        oc = [r["over_com"] for r in rows]
        if all(v is not None for v in gap + oc):
            lines.append(f"  Spearman(overcommitment, defect gap) {_corr(spearman(oc, gap))}")
        lines.append("")
    if len(names) > 1:
        a, b = boards[names[0]], boards[names[-1]]
        acc_a, acc_b = [r["acc"] for r in a], [r["acc"] for r in b]
        lines += [
            f"{names[0]} -> {names[-1]}:",
            f"  largest accuracy change for one system {max(abs(x - y) for x, y in zip(acc_a, acc_b)):.1f} points",
            (
                f"  accuracy ranking: Spearman {_corr(spearman(acc_a, acc_b))}, "
                f"Pearson {_corr(pearson(acc_a, acc_b))}"
            ),
            "",
        ]
    lines.append(f"scenario accuracy on [{names[-1]}], mean across systems:")
    lines.append(f"  lowest  {order[0]} {table[order[0]]['mean']:.1f}")
    lines.append(f"  highest {order[-1]} {table[order[-1]]['mean']:.1f}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobs", nargs="+", help="job dirs or globs, one per system")
    ap.add_argument("--out", required=True, help="directory for the CSVs and summary.txt")
    ap.add_argument(
        "--cohort",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="score against this cohort file's labels; repeat to compare cohorts",
    )
    args = ap.parse_args()

    if os.environ.get("CLINICARE_GOLD_CSV"):
        print("unset CLINICARE_GOLD_CSV and pass the file as --cohort instead", file=sys.stderr)
        return 2
    cohorts: dict[str, dict | None] = {}
    for spec in args.cohort:
        name, sep, path = spec.partition("=")
        if not sep or not name or name in cohorts:
            print(f"--cohort wants a distinct NAME=PATH, got {spec!r}", file=sys.stderr)
            return 2
        cohorts[name] = read_cohort(path)
    if not cohorts:
        cohorts[AS_RUN] = None

    job_dirs = [d for pat in args.jobs for d in sorted(glob.glob(pat)) if os.path.isdir(d)]
    systems = [s for s in (load_system(d) for d in job_dirs) if s["trials"]]
    if not systems:
        print("no job dirs with gradeable trials matched", file=sys.stderr)
        return 1
    disambiguate_labels(systems)
    tasks = sorted(set.intersection(*(set(s["trials"]) for s in systems)))
    dropped = len(set().union(*(set(s["trials"]) for s in systems))) - len(tasks)
    if not tasks:
        print("the jobs share no task ids", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    norule = amb_no_rule_scenarios()
    boards, scored = {}, {}
    for name, cohort in cohorts.items():
        scored[name] = on_cohort(systems, tasks, cohort)
        boards[name] = leaderboard(scored[name], norule)
        write_leaderboard(os.path.join(args.out, f"leaderboard_{name}.csv"), boards[name])
    if len(boards) > 1:
        write_label_versions(os.path.join(args.out, "label_versions.csv"), boards)
    last = list(cohorts)[-1]
    order, table = per_scenario(scored[last])
    write_per_scenario(os.path.join(args.out, "per_scenario.csv"), scored[last], order, table)
    text = summary(boards, order, table, len(tasks))
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(text)
    print(text, end="")
    if dropped:
        print(f"\n{dropped} case(s) missing from at least one job were left out of every table")
    print(f"\nwrote {args.out}/: " + ", ".join(sorted(os.listdir(args.out))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
