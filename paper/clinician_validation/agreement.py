"""Agreement statistics for the clinician validation: every kappa and interval in the paper.

Three subcommands, one per comparison. All print aggregates only.

  blind        Blind clinician verdicts vs the reference labels (Results, "Independent validation
               of the reference labels"). Reads cb_audit_partA_verdicts.csv from
               clinician_audit.py. Reports the match rate with a Wilson interval, Cohen's kappa
               with a bootstrap interval, the match rate by how the labelling ensemble voted, and
               the disagreements by type.

  calibration  The original calibration round: clinicians who saw the labelling configurations'
               evidence. Single reads (Sample A), the double-read subset (Sample B), each
               clinician of the double-read subset, all reads, and clinician vs clinician.

  judge        Clinician vs the process judge, per rubric item (Supplementary Information, "Judge
               reliability and independence"). Reads cb_audit_partB_items.csv and, for the
               run-level defect agreement, cb_audit_partB_runs.csv.

    python3 -I agreement.py blind --part-a cb_audit_partA_verdicts.csv --export <export.csv> \
        --cohort original=<v1>/full750.csv --cohort corrected=<v2>/full750.csv
    python3 -I agreement.py calibration --reads <round1_reads.csv> \
        --cohort original=<v1>/full750.csv --cohort corrected=<v2>/full750.csv \
        --ensemble <label_agreement_full750.csv>
    python3 -I agreement.py judge --items cb_audit_partB_items.csv --runs cb_audit_partB_runs.csv

Intervals. Proportions carry a Wilson score interval. Kappa carries a percentile bootstrap
interval from 5,000 resamples (seed 0) of the unit that was sampled: the case for verdicts, the
run for rubric items, so the items of one run are resampled together.

Inputs (all MIMIC-derived; keep them outside the repo):
  --export    the review platform's export (see clinician_audit.py). Used only to map the
              platform's Task ID back to the benchmark task id, which the audit outputs omit.
  --cohort    NAME=full750.csv from a cohort bundle: task_id, expected_label.
  --reads     one row per calibration case: case_id, review_level, cb_verdicts. cb_verdicts holds
              each read as SLOT:VERDICT(...), with slots R4 (single reads) and R5, R6 (the two
              clinicians of the double-read subset) and verdicts YES, NO, IND-LOD, IND-MA.
  --ensemble  the labelling ensemble's consensus when the calibration ran (analyze_labels.py
              output): task_id, consensus, agreement. The calibration statistics in the original
              submission were computed against it.
"""

from __future__ import annotations

import argparse
import collections
import csv
import math
import os
import random
import re
import sys

csv.field_size_limit(sys.maxsize)

YES, NO = "YES", "NO"
LOD, MA = "INDETERMINATE_LACK_OF_DATA", "INDETERMINATE_MEDICAL_AMBIGUITY"
SHORT = {YES: "Yes", NO: "No", LOD: "LoD", MA: "MA"}
READ_LABEL = {"YES": YES, "NO": NO, "IND-LOD": LOD, "IND-MA": MA}
READ_RE = re.compile(r"(R\d):([A-Z-]+)\(")
TIERS = (("unanimous", "unanimous"), ("2v1", "two-to-one"), ("split", "no majority"))
B, SEED = 5000, 0


# --------------------------------------------------------------------------- statistics
def kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa over the labels that occur. Raises ZeroDivisionError when chance agreement is
    1 (both raters constant), which a bootstrap resample can hit."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def boot(groups: list[list[tuple[str, str]]]) -> tuple[float, float]:
    """Percentile interval for kappa, resampling groups (cases or runs) with replacement."""
    rnd = random.Random(SEED)
    ks = []
    for _ in range(B):
        s = [pair for _ in groups for pair in groups[rnd.randrange(len(groups))]]
        try:
            ks.append(kappa(s))
        except ZeroDivisionError:
            pass
    ks.sort()
    return ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]


def report(name: str, groups: list[list[tuple[str, str]]], rate_ci: bool = True) -> None:
    pairs = [p for g in groups for p in g]
    k, n = sum(a == b for a, b in pairs), len(pairs)
    lo, hi = boot(groups)
    rate = f"{k}/{n} ({100 * k / n:.0f}%"
    if rate_ci:
        wl, wh = wilson(k, n)
        rate += f", Wilson {wl:.0f} to {wh:.0f}"
    print(f"{name}: {rate}), kappa {kappa(pairs):.2f} ({lo:.2f} to {hi:.2f})")


def disagreement(ref: str, read: str) -> str:
    definitive = (YES, NO)
    if ref == read:
        return "agree"
    if ref in definitive and read not in definitive:
        return "clinician deferred, reference committed"
    if ref not in definitive and read in definitive:
        return "clinician committed, reference deferred"
    if ref in definitive and read in definitive:
        return "opposite definitive verdicts"
    return "swap between the two Indeterminate classes"


# --------------------------------------------------------------------------- inputs
def read_csv(path: str, **kw) -> list[dict]:
    with open(path, newline="", **kw) as f:
        return list(csv.DictReader(f))


def cohorts(specs: list[str]) -> dict[str, dict[str, str]]:
    out = {}
    for spec in specs:
        if "=" not in spec:
            sys.exit(f"--cohort expects NAME=full750.csv, got {spec!r}")
        name, path = spec.split("=", 1)
        out[name] = {r["task_id"]: r["expected_label"].strip().upper() for r in read_csv(path)}
    return out


def platform_to_task(export: str) -> dict[str, str]:
    """Review-platform Task ID -> benchmark task id, read from the chart page each task showed."""
    out: dict[str, str] = {}
    for r in read_csv(export, encoding="utf-8-sig"):
        page = os.path.basename(r["Part A Source URL"].split("?")[0])
        if page.endswith(".html"):
            out.setdefault(r["Task ID"], page[: -len(".html")])
    return out


# --------------------------------------------------------------------------- blind review
def cmd_blind(a: argparse.Namespace) -> None:
    rows = read_csv(a.part_a)
    to_task = platform_to_task(a.export)
    labels = cohorts(a.cohort)
    first = next(iter(labels.values()))
    missing = [r["outlier_task_id"] for r in rows if to_task.get(r["outlier_task_id"]) not in first]
    if missing:
        sys.exit(f"{len(missing)} audited tasks do not join to the cohort: {missing[:5]}")
    task = {r["outlier_task_id"]: to_task[r["outlier_task_id"]] for r in rows}
    read = {r["outlier_task_id"]: r["cb_verdict"].strip().upper() for r in rows}
    print(f"blind reads: {len(rows)}")
    for name, lab in labels.items():
        ref = {o: lab[t] for o, t in task.items()}
        print(f"\n== reference labels: {name} ==")
        report("all cases", [[(ref[o], read[o])] for o in ref])
        for key, title in TIERS:
            sub = [o for r in rows if r["oracle_agreement_tier"] == key for o in [r["outlier_task_id"]]]
            if sub:
                k = sum(ref[o] == read[o] for o in sub)
                lo, hi = wilson(k, len(sub))
                print(f"  {title}: {k}/{len(sub)} ({100 * k / len(sub):.0f}%, Wilson {lo:.0f} to {hi:.0f})")
        kinds = collections.Counter(disagreement(ref[o], read[o]) for o in ref)
        print(f"  disagreements: {len(rows) - kinds['agree']}")
        for kind, c in kinds.most_common():
            if kind != "agree":
                print(f"    {kind}: {c}")
    names = list(labels)
    for other in names[1:]:
        moved = [o for o, t in task.items() if labels[names[0]][t] != labels[other][t]]
        print(f"\nblind-review cases whose label differs between {names[0]} and {other}: {len(moved)}")
        for o in moved:
            t = task[o]
            was, now = labels[names[0]][t], labels[other][t]
            print(f"  {SHORT[was]} -> {SHORT[now]} | clinician {SHORT[read[o]]} | "
                  f"{disagreement(was, read[o])} => {disagreement(now, read[o])}")


# --------------------------------------------------------------------------- calibration round
def reads_of(row: dict) -> dict[str, str]:
    return {m.group(1): READ_LABEL[m.group(2)] for m in READ_RE.finditer(row["cb_verdicts"])}


def cmd_calibration(a: argparse.Namespace) -> None:
    rows = [r for r in read_csv(a.reads) if r["review_level"] == "case verdict calibration"]
    labels = cohorts(a.cohort)
    single = [r for r in rows if "R4" in reads_of(r)]
    double = [r for r in rows if "R5" in reads_of(r)]
    print(f"calibration cases: {len(rows)} ({len(single)} single reads, {len(double)} double reads)")

    print("\n== clinician vs clinician (double-read subset) ==")
    report("R5 vs R6", [[(reads_of(r)["R5"], reads_of(r)["R6"])] for r in double])

    ens = {}
    if a.ensemble:
        ens = {r["task_id"]: r for r in read_csv(a.ensemble)}
        print("\n== reference: the ensemble consensus when the calibration ran ==")
        sub = [r for r in single if ens[r["case_id"]]["agreement"] != "split"]
        report("single reads, cases with a majority",
               [[(ens[r["case_id"]]["consensus"], reads_of(r)["R4"])] for r in sub])

    for name, lab in labels.items():
        print(f"\n== reference labels: {name} ==")
        ins = [r for r in single if r["case_id"] in lab]
        report("single reads, cases in the cohort", [[(lab[r["case_id"]], reads_of(r)["R4"])] for r in ins])
        ind = [r for r in double if r["case_id"] in lab]
        for who in ("R5", "R6"):
            report(f"double-read subset, {who}, cases in the cohort",
                   [[(lab[r["case_id"]], reads_of(r)[who])] for r in ind], rate_ci=False)
            if ens:
                # Cases re-sampled out of the cohort after the calibration have no cohort label;
                # they are scored against the ensemble consensus they were read under.
                ref = {r["case_id"]: lab.get(r["case_id"]) or ens[r["case_id"]]["consensus"] for r in double}
                keep = [r for r in double if ref[r["case_id"]]]
                report(f"double-read subset, {who}, all cases (ensemble consensus outside the cohort)",
                       [[(ref[r["case_id"]], reads_of(r)[who])] for r in keep], rate_ci=False)
        allr = [r for r in rows if r["case_id"] in lab]
        report("all reads, cases in the cohort",
               [[(lab[r["case_id"]], v) for v in reads_of(r).values()] for r in allr])


# --------------------------------------------------------------------------- clinician vs judge
def cmd_judge(a: argparse.Namespace) -> None:
    grade = {"met": "Y", "not met": "N", "Yes": "Y", "No": "N"}
    items = [x for x in read_csv(a.items) if x["cb_grade"] in ("Yes", "No")]
    print("== clinician vs judge, rubric items graded Yes or No (runs resampled) ==")
    for kind in (None, "must-do", "must-not"):
        runs = collections.defaultdict(list)
        for x in items:
            if kind is None or x["item_type"] == kind:
                runs[x["outlier_task_id"]].append((grade[x["judge_grade"]], grade[x["cb_grade"]]))
        report(f"{kind or 'all items'} ({len(runs)} runs)", list(runs.values()), rate_ci=False)
    if a.runs:
        runs_ = read_csv(a.runs)
        # A run where the clinician marked no must-not item Yes but could not grade one of them has
        # no clinician yes/no on "any defect". Derived from the items here as well, so that a runs
        # file written before clinician_audit.py recorded "unknown" is read the same way.
        must_not = collections.defaultdict(list)
        for x in read_csv(a.items):
            if x["item_type"] == "must-not":
                must_not[x["outlier_task_id"]].append(x["cb_grade"])
        for r in runs_:
            g = must_not.get(r["outlier_task_id"], [])
            if "Yes" not in g and any(v not in ("Yes", "No") for v in g):
                r["cb_defect"] = "unknown"
        n_unknown = sum(r["cb_defect"] == "unknown" for r in runs_)
        runs_ = [r for r in runs_ if r["cb_defect"] in ("yes", "no")]
        print("\n== process defect (any must-not criterion violated), per run ==")
        print(f"{len(runs_)} runs with a clinician yes/no; {n_unknown} left out "
              "(no violation found, but a must-not item could not be graded)")
        for name, sub in (("all runs", runs_),
                          ("correct-verdict runs", [r for r in runs_ if r["verdict_correct"] == "yes"]),
                          ("wrong-verdict runs", [r for r in runs_ if r["verdict_correct"] == "no"])):
            pairs = [(r["judge_defect"], r["cb_defect"]) for r in sub]
            k = sum(x == y for x, y in pairs)
            print(f"{name}: {k}/{len(pairs)} ({100 * k / len(pairs):.0f}%), kappa {kappa(pairs):.2f}")
        cell = [r for r in runs_ if r["judge_defect"] == "yes" and r["verdict_correct"] == "yes"]
        print(f"correct runs the judge flagged as defective: {len(cell)}; "
              f"the clinician also found a defect in {sum(r['cb_defect'] == 'yes' for r in cell)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("blind")
    p.add_argument("--part-a", required=True)
    p.add_argument("--export", required=True)
    p.add_argument("--cohort", action="append", required=True, metavar="NAME=full750.csv")
    p.set_defaults(fn=cmd_blind)
    p = sub.add_parser("calibration")
    p.add_argument("--reads", required=True)
    p.add_argument("--cohort", action="append", required=True, metavar="NAME=full750.csv")
    p.add_argument("--ensemble")
    p.set_defaults(fn=cmd_calibration)
    p = sub.add_parser("judge")
    p.add_argument("--items", required=True)
    p.add_argument("--runs")
    p.set_defaults(fn=cmd_judge)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
