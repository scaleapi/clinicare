"""Does the process judge flag longer trajectories more often, and would it matter if it did?

The analysis behind Supplementary Information, "Trajectory length and process grading". A judge
that reads more text has more chances to find a violation, so a must-not flag could depend on how
long the trajectory is and not only on what the agent did. Three checks, all on stored runs:

  1. Within scenario and system, how the probability of a flagged defect moves with trajectory
     length. A linear probability model of the flag on log2(length) with scenario-by-system fixed
     effects (each cell is demeaned), standard errors clustered on the case. Reported over all
     runs, over runs with a correct verdict (the only runs where a flag changes defect-free
     accuracy), and over correct runs that were not graded in chunks.
  2. Whether systems with longer trajectories are flagged more: the rank correlation, across
     systems, between median trajectory length and the defect gap. Then a worst case: if the whole
     within-system association were grading bias, how far defect-free accuracy and its ranking
     would move with every system adjusted to a common trajectory length, at the point estimate
     and at the upper confidence limit of the slope.
  3. Chunked grading. Runs whose report and trajectory exceed the judge's single-pass limit are
     graded in chunks and a criterion counts as met when any chunk meets it, which can add a
     must-not flag. How many runs that is, and the most defect-free accuracy could rise if every
     flag on a chunked, correct run were an artefact.

    python3 -I length_bias.py --grades <dir> --cohort <v2>/full750.csv

--grades holds one directory per system (each can be a Harbor job dir; --grades itself is their
parent), each with <trial>/verifier/grades_detail.json and reward.json. --cohort is the cohort bundle's full750.csv
and sets what counts as correct. With CLINICARE_REGRADE_ROOT set, the process grades, the
trajectory length and the chunking record are taken from <root>/<job>/<trial>/grades_detail.json
where it exists, as in score_clinicare.py; the paper's numbers use that regrade.

Length is `trajectory_chars` as the judge wrote it: the characters of the trajectory as rendered
for the judge, without the report. A run counts as chunked when its grades carry
`process_chunk_info`. Runs without a report are left out, so defect-free accuracy here is over
report-present runs, as in the paper. A run that has a report but no recorded length or no process
grades is left out too; the scorer keeps such a run, so the count is printed with the totals.

Prints aggregates only. Inputs are MIMIC-derived: keep them outside the repo. No dependencies
beyond the standard library.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys

csv.field_size_limit(sys.maxsize)
REGRADE_ROOT = os.environ.get("CLINICARE_REGRADE_ROOT") or None


def read_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f) or {}


def sprung(graded: list[dict]) -> int:
    """1 if any must-not (negative-weight) criterion was graded met."""
    return int(any(str(c.get("weight", "")).strip().startswith("-")
                   and str(c.get("grade", "")).strip().lower() == "met" for c in graded))


def read_cohort(path: str) -> dict[str, tuple[str, str]]:
    """{task_id: (reference label, scenario id)}."""
    with open(path, newline="") as f:
        return {r["task_id"]: (r["expected_label"].strip().upper(), r.get("scenario_id") or "")
                for r in csv.DictReader(f)}


def load_runs(grades: str, cohort: dict[str, tuple[str, str]]) -> tuple[list[dict], dict[str, int]]:
    """One record per report-present run with a recorded length, over every system in `grades`,
    and how many cohort runs were left out: without a report, or with one but no length or grades."""
    runs, left_out = [], {"no_report": 0, "ungraded": 0}
    for job in sorted(glob.glob(os.path.join(grades, "*", ""))):
        system = os.path.basename(os.path.normpath(job))
        for gd in sorted(glob.glob(os.path.join(job, "*", "verifier", "grades_detail.json"))):
            v = os.path.dirname(gd)
            trial = os.path.basename(os.path.dirname(v))
            task = trial.rsplit("__", 1)[0]
            if task not in cohort:
                continue
            if read_json(os.path.join(v, "reward.json")).get("report_present", 1) == 0:
                left_out["no_report"] += 1
                continue
            own = read_json(gd)
            # Process grades, length and chunking come from one grading: the regrade overlay when
            # it graded this trial, else the trial's own files. The verdict is never the overlay's.
            src = read_json(os.path.join(REGRADE_ROOT, system, trial, "grades_detail.json")) if REGRADE_ROOT else {}
            if not src.get("process_graded"):
                src = own
            if src.get("process_graded"):
                graded, chars = src["process_graded"], src.get("trajectory_chars")
                chunked = bool(src.get("process_chunk_info") or src.get("chunk_info"))
            else:
                # The process grader's own file (metrics/process.py), which holds all three.
                pj = read_json(os.path.join(v, "process.json"))
                graded, chars, chunked = pj.get("graded") or [], pj.get("trajectory_chars"), bool(pj.get("chunk_info"))
            if not chars or not graded:
                left_out["ungraded"] += 1
                continue
            label, scenario = cohort[task]
            runs.append({
                "system": system, "scenario": scenario or own.get("case_id") or "", "task": task,
                "flag": sprung(graded), "chars": int(chars), "x": math.log2(int(chars)),
                "correct": int(((own.get("agent_label") or "").strip().upper() or None) == label),
                "chunked": chunked,
            })
    return runs, left_out


def within_cell_slope(runs: list[dict]) -> tuple[float, float, float]:
    """Points of flag probability per doubling of length, with a 95% interval.

    The flag and log2(length) are demeaned within each scenario-by-system cell; the standard error
    is clustered on the case, since one case is answered by every system.
    """
    cells: dict[tuple, list[dict]] = {}
    for r in runs:
        cells.setdefault((r["system"], r["scenario"]), []).append(r)
    xd, yd, case = [], [], []
    for rs in cells.values():
        mx, my = st.fmean(r["x"] for r in rs), st.fmean(r["flag"] for r in rs)
        for r in rs:
            xd.append(r["x"] - mx)
            yd.append(r["flag"] - my)
            case.append(r["task"])
    sxx = sum(a * a for a in xd)
    if not sxx:
        raise SystemExit("no variation in length within any scenario-by-system cell")
    b = sum(a * c for a, c in zip(xd, yd)) / sxx
    score: dict[str, float] = {}
    for a, c, k in zip(xd, yd, case):
        score[k] = score.get(k, 0.0) + a * (c - b * a)
    g = len(score)
    se = math.sqrt(sum(s * s for s in score.values())) / sxx * math.sqrt(g / (g - 1))
    return 100 * b, 100 * (b - 1.96 * se), 100 * (b + 1.96 * se)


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
    ma, mb = st.fmean(ra), st.fmean(rb)
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den if den else float("nan")


def by_system(runs: list[dict]) -> list[dict]:
    """Per system: n, median length, accuracy, defect-free accuracy and the gap, over these runs."""
    common = st.fmean(r["x"] for r in runs if r["correct"])  # mean log2 length of correct runs
    out = []
    for system in sorted({r["system"] for r in runs}):
        rs = [r for r in runs if r["system"] == system]
        ok = [r for r in rs if r["correct"]]
        n = len(rs)
        out.append({
            "system": system, "n": n, "median": st.median(r["chars"] for r in rs),
            "acc": 100 * len(ok) / n, "dfa": 100 * sum(1 - r["flag"] for r in ok) / n,
            # Doublings above the common length, summed over correct runs: a slope of s points per
            # doubling, if it were all bias, would have cost this system s * excess points.
            "excess": sum(r["x"] - common for r in ok) / n,
            "chunked": sum(r["chunked"] for r in rs),
            "chunked_flagged_correct": sum(r["chunked"] and r["correct"] and r["flag"] for r in rs),
        })
    for s in out:
        s["gap"] = s["acc"] - s["dfa"]
    return out


def adjusted(systems: list[dict], slope: float) -> dict:
    """Defect-free accuracy with every system moved to the common length, at `slope` per doubling."""
    adj = [s["dfa"] + slope * s["excess"] for s in systems]
    raw = [s["dfa"] for s in systems]
    order = lambda v: sorted(range(len(v)), key=lambda i: (-v[i], systems[i]["system"]))  # noqa: E731
    o_raw, o_adj = order(raw), order(adj)
    same_top = next((k for k, (a, b) in enumerate(zip(o_raw, o_adj)) if a != b), len(systems))
    return {
        "shift": (min(a - r for a, r in zip(adj, raw)), max(a - r for a, r in zip(adj, raw))),
        "gap": (min(s["acc"] - a for s, a in zip(systems, adj)), max(s["acc"] - a for s, a in zip(systems, adj))),
        "rho": spearman(raw, adj), "same_top": same_top,
        "moved": [(systems[i]["system"], o_raw.index(i) + 1, o_adj.index(i) + 1)
                  for i in o_raw if o_raw.index(i) != o_adj.index(i)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grades", required=True, help="directory holding one directory per system")
    ap.add_argument("--cohort", required=True, help="the cohort bundle's full750.csv")
    a = ap.parse_args()
    runs, left_out = load_runs(a.grades, read_cohort(a.cohort))
    if not runs:
        sys.exit("no report-present runs with a recorded trajectory length under --grades")
    correct = [r for r in runs if r["correct"]]
    systems = by_system(runs)
    print(f"systems {len(systems)}, runs {len(runs)}, correct {len(correct)}, "
          f"flagged {sum(r['flag'] for r in runs)}, chunked {sum(r['chunked'] for r in runs)}")
    print(f"left out: {left_out['no_report']} without a report, "
          f"{left_out['ungraded']} with a report but no recorded length or process grades")
    med = [s["median"] for s in systems]
    print(f"trajectory length (characters): median {st.median(r['chars'] for r in runs):,.0f}; "
          f"system medians {min(med):,.0f} to {max(med):,.0f}")

    print("\n1. Flag probability per doubling of length, within scenario and system")
    subsets = [("all runs", runs), ("correct runs", correct),
               ("correct, not chunked", [r for r in correct if not r["chunked"]])]
    slopes = {}
    for name, rs in subsets:
        slopes[name] = within_cell_slope(rs)
        b, lo, hi = slopes[name]
        print(f"   {name:22s} n={len(rs):6d}  {b:+.2f} points (95% CI {lo:+.2f} to {hi:+.2f})")

    print("\n2. Across systems")
    gaps = [s["gap"] for s in systems]
    longest = max(systems, key=lambda s: s["median"])
    print(f"   Spearman, median length vs defect gap: {spearman(med, gaps):+.2f}")
    print(f"   longest trajectories: {longest['system']} (gap {longest['gap']:.1f}, "
          f"rank {sorted(gaps).index(longest['gap']) + 1} of {len(gaps)} from the smallest)")
    b, _, hi = slopes["correct runs"]
    for name, s in (("point estimate", b), ("upper confidence limit", hi)):
        r = adjusted(systems, s)
        print(f"   adjusted to a common length at the {name} ({s:.2f} per doubling):")
        print(f"     defect-free accuracy changes by {r['shift'][0]:+.1f} to {r['shift'][1]:+.1f} points; "
              f"defect gap {r['gap'][0]:.1f} to {r['gap'][1]:.1f} "
              f"(unadjusted {min(gaps):.1f} to {max(gaps):.1f})")
        print(f"     ranking: Spearman {r['rho']:.2f} with the unadjusted order; "
              f"the first {r['same_top']} of {len(systems)} places are unchanged")
        for system, was, now in r["moved"]:
            print(f"       {system}: {was} -> {now}")

    print("\n3. Chunked grading")
    ch = [r for r in runs if r["chunked"]]
    top = max(systems, key=lambda s: s["chunked"])
    print(f"   chunked runs: {len(ch)} ({100 * len(ch) / len(runs):.1f}%), {top['chunked']} of them from {top['system']}")
    print(f"   chunked with a correct verdict: {sum(r['correct'] for r in ch)}; "
          f"correct and flagged: {sum(r['correct'] and r['flag'] for r in ch)}")
    rise = sorted(((100 * s["chunked_flagged_correct"] / s["n"], s["system"]) for s in systems), reverse=True)
    others = f" and by at most {rise[1][0]:.1f} for any other system" if len(rise) > 1 else ""
    print(f"   if every such flag were an artefact, defect-free accuracy would rise by "
          f"{rise[0][0]:.1f} points for {rise[0][1]}{others}")


if __name__ == "__main__":
    main()
