"""Re-score the leaderboard systems on other reference labels, without re-running anything.

Two questions from the revision:

  1. Label corrections. How far do verdict accuracy, overcommitment, overabstention and the
     defect gap move when the stored runs are scored on the corrected cohort instead of the
     original one, and does the accuracy ranking hold (Spearman rho, midranks for ties)?
  2. Clinician labels. On the blind-review cases, with the clinician's verdict as the reference,
     does every system still overcommit more often than it overabstains?

    python3 -I rescore_systems.py --grades <dir> \
        --cohort original=<v1>/full750.csv --cohort corrected=<v2>/full750.csv \
        --part-a cb_audit_partA_verdicts.csv --export <export.csv>

--grades holds one directory per system, each with <trial>/verifier/grades_detail.json (the
agent's parsed label), the judge's process grades in <trial>/verifier/process.json (or, in a tree
regraded in one pass, inside grades_detail.json) and, when present, reward.json. A Harbor job dir
per system works. With CLINICARE_REGRADE_ROOT set, process grades are taken from that regrade
tree where it has them, as in score_clinicare.py; the paper's defect gaps use those grades. The first --cohort is the baseline the others are compared with. --part-a
and --export (see agreement.py) add the clinician-label columns; leave both out to skip them.

Definitions follow benchmark/eval/report/paired_tests.py: accuracy over all trials; the defect gap
is accuracy minus defect-free accuracy over trials with a report; overcommitment is the share of
deferral cases answered Yes or No; overabstention is the share of definitive cases answered
Indeterminate. Prints aggregates only. Inputs are MIMIC-derived: keep them outside the repo.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import sys

# Named explicitly so the import also resolves under `python3 -I`, which drops the script dir.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agreement import cohorts, platform_to_task, read_csv  # noqa: E402

csv.field_size_limit(sys.maxsize)

DEFINITIVE = ("YES", "NO")
DEFERRAL = ("INDETERMINATE_LACK_OF_DATA", "INDETERMINATE_MEDICAL_AMBIGUITY")


def sprung(graded: list[dict]) -> int:
    """1 if any must-not (negative-weight) criterion was graded met."""
    return int(any(str(c.get("weight", "")).strip().startswith("-")
                   and str(c.get("grade", "")).strip().lower() == "met" for c in graded))


REGRADE_ROOT = os.environ.get("CLINICARE_REGRADE_ROOT") or None
REGRADE_HITS = [0]  # trials whose process grades came from the overlay


def read_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_system(path: str) -> dict[str, dict]:
    trials = {}
    for gd in glob.glob(os.path.join(path, "*", "verifier", "grades_detail.json")):
        trial = os.path.basename(os.path.dirname(os.path.dirname(gd)))
        with open(gd) as f:
            g = json.load(f)
        v = os.path.dirname(gd)
        r = read_json(os.path.join(v, "reward.json"))
        # Process grades, in the order score_clinicare.py takes them: the CLINICARE_REGRADE_ROOT
        # overlay (<root>/<job>/<trial>/grades_detail.json) when it has grades for the trial, then
        # the trial's own grades_detail.json ("process_graded"). A trial graded after the run has
        # neither and keeps its grades in verifier/process.json ("graded"). The verdict is never
        # taken from the overlay.
        graded = []
        if REGRADE_ROOT:
            job = os.path.basename(os.path.normpath(os.path.abspath(path)))
            graded = read_json(os.path.join(REGRADE_ROOT, job, trial, "grades_detail.json")).get("process_graded") or []
            REGRADE_HITS[0] += bool(graded)
        graded = (graded or g.get("process_graded")
                  or read_json(os.path.join(v, "process.json")).get("graded") or [])
        trials[trial.rsplit("__", 1)[0]] = {
            "pred": (g.get("agent_label") or "").strip().upper() or None,
            "stored_label": g.get("ground_truth_label"),
            "defect": sprung(graded),
            "report": r.get("report_present", 1),
            "stored_correct": r.get("outcome_correct"),
            # The verifier stopped before scoring (benchmark/metric.py: VERIFIER_FAILED_KEYS).
            "verifier_failed": any(r.get(k) for k in ("rubrics_load_failed", "judge_launch_failed")),
        }
    return trials


def summarize(trials: dict[str, dict], ref: dict[str, str], tasks: list[str]) -> dict:
    # A task with no stored trial counts as a run without a report: incorrect, not dropped.
    missing = {"pred": None, "defect": 0, "report": 0}
    ts = [(trials.get(k, missing), ref[k]) for k in tasks if k in ref]
    n = len(ts)
    with_report = [(t, g) for t, g in ts if t["report"] != 0]
    correct = lambda t, g: t["pred"] == g  # noqa: E731
    rc = sum(correct(t, g) for t, g in with_report)
    clean = sum(correct(t, g) and not t["defect"] for t, g in with_report)
    dfr = [(t, g) for t, g in ts if g in DEFERRAL]
    dfn = [(t, g) for t, g in ts if g in DEFINITIVE]
    return {
        "n": n,
        "acc": 100 * sum(correct(t, g) for t, g in ts) / n,
        "gap": 100 * (rc - clean) / len(with_report) if with_report else float("nan"),
        "oc": 100 * sum(t["pred"] in DEFINITIVE for t, _ in dfr) / len(dfr) if dfr else float("nan"),
        "oa": 100 * sum(t["pred"] in DEFERRAL for t, _ in dfn) / len(dfn) if dfn else float("nan"),
        "n_dfr": len(dfr), "n_def": len(dfn),
    }


def ranks(v: list[float]) -> list[float]:
    """Midranks, so tied systems share a rank."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--cohort", action="append", required=True, metavar="NAME=full750.csv")
    ap.add_argument("--part-a")
    ap.add_argument("--export")
    a = ap.parse_args()
    if bool(a.part_a) != bool(a.export):
        sys.exit("--part-a and --export go together")

    labels = cohorts(a.cohort)
    base, *others = labels
    systems = {d: load_system(os.path.join(a.grades, d)) for d in sorted(os.listdir(a.grades))
               if os.path.isdir(os.path.join(a.grades, d))}
    systems = {k: v for k, v in systems.items() if v}
    names = list(systems)
    if not names:
        sys.exit(f"no <system>/<trial>/verifier/grades_detail.json under {a.grades}")
    if REGRADE_ROOT:
        print(f"CLINICARE_REGRADE_ROOT: process grades taken from the overlay for {REGRADE_HITS[0]} trials")
    # These are kept and counted as incorrect, like a task with no stored trial, which is how the
    # figures in the paper were computed. score_clinicare.py leaves them out instead, so say how
    # many there are: a nonzero count is the size of the difference between the two conventions.
    failed = sum(t["verifier_failed"] for tr in systems.values() for t in tr.values())
    print(f"trials whose verifier failed before scoring (counted as incorrect): {failed}")
    print(f"systems: {len(names)}; trials per system: {min(map(len, systems.values()))} to "
          f"{max(map(len, systems.values()))}")
    # The stored runs must have been scored on the baseline cohort, or "published" is not what
    # the first column shows.
    stale = sum(t["stored_label"] != labels[base].get(k) for tr in systems.values() for k, t in tr.items())
    off = sum(t["stored_correct"] is not None and int(t["stored_correct"]) != int(t["pred"] == labels[base].get(k))
              for tr in systems.values() for k, t in tr.items())
    print(f"stored label != {base}: {stale} trials | stored correctness != (agent label == {base}): {off}")

    tasks = sorted(labels[base])
    res = {n: {c: summarize(systems[n], labels[c], tasks) for c in labels} for n in names}
    col = lambda c, m: [res[n][c][m] for n in names]  # noqa: E731
    rng = lambda c, m: f"{min(col(c, m)):.1f} to {max(col(c, m)):.1f}"  # noqa: E731

    print(f"\n{'system':40}" + "".join(f"{c + ' acc':>16}" for c in labels))
    for n in sorted(names, key=lambda n: -res[n][base]["acc"]):
        print(f"{n:40}" + "".join(f"{res[n][c]['acc']:16.1f}" for c in labels))
    for c in labels:
        print(f"\n{c}: accuracy {rng(c, 'acc')} | overcommitment {rng(c, 'oc')} | "
              f"overabstention {rng(c, 'oa')} | defect gap {rng(c, 'gap')}")
        print(f"  systems that overcommit more than they overabstain: "
              f"{sum(res[n][c]['oc'] > res[n][c]['oa'] for n in names)} of {len(names)}")
    for c in others:
        delta = max(abs(res[n][c]["acc"] - res[n][base]["acc"]) for n in names)
        print(f"\n{c} vs {base}: largest accuracy change {delta:.1f} points; "
              f"Spearman rho of accuracy {spearman(col(c, 'acc'), col(base, 'acc')):.2f}")

    if not a.part_a:
        return
    to_task = platform_to_task(a.export)
    clin = {to_task[r["outlier_task_id"]]: r["cb_verdict"].strip().upper() for r in read_csv(a.part_a)}
    cases = list(clin)
    cres = {n: summarize(systems[n], clin, cases) for n in names}
    ccol = lambda m: [cres[n][m] for n in names]  # noqa: E731
    crng = lambda m: f"{min(ccol(m)):.1f} to {max(ccol(m)):.1f}"  # noqa: E731
    first = cres[names[0]]
    print(f"\n== clinician verdicts as the reference ({len(cases)} blind-review cases: "
          f"{first['n_dfr']} deferral, {first['n_def']} definitive) ==")
    print(f"accuracy {crng('acc')} | overcommitment {crng('oc')} | overabstention {crng('oa')} | "
          f"defect gap {crng('gap')}")
    print(f"systems that overcommit more than they overabstain: "
          f"{sum(cres[n]['oc'] > cres[n]['oa'] for n in names)} of {len(names)}")
    for c in labels:
        same = [summarize(systems[n], labels[c], cases)["acc"] for n in names]
        print(f"Spearman rho of accuracy, clinician labels vs {c}: all cases "
              f"{spearman(ccol('acc'), col(c, 'acc')):.2f}; the same {len(cases)} cases "
              f"{spearman(ccol('acc'), same):.2f}")
    # Percentile interval for rho against the baseline ranking, resampling the blind-review cases
    # (5,000 resamples, seed 0). The full-cohort accuracies are held fixed.
    rnd = random.Random(0)
    full = col(base, "acc")
    rhos = []
    for _ in range(5000):
        s = [cases[rnd.randrange(len(cases))] for _ in cases]
        acc = [100 * sum(systems[n].get(k, {}).get("pred") == clin[k] for k in s) / len(s) for n in names]
        try:
            rhos.append(spearman(acc, full))
        except ZeroDivisionError:
            pass
    rhos.sort()
    print(f"  95% interval, clinician labels vs {base} (all cases): "
          f"{rhos[int(0.025 * len(rhos))]:.2f} to {rhos[int(0.975 * len(rhos)) - 1]:.2f}")


if __name__ == "__main__":
    main()
