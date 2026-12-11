"""Tests for paper_tables.py and the reference-label overlay it shares with score_clinicare.py.

Two synthetic systems answer four cases in two scenarios; a "corrected" cohort moves one label from
YES to INDETERMINATE_LACK_OF_DATA. Every expected value below is worked out by hand from that
fixture, not taken from another implementation. No patient data and no real runs are needed.

    python3 benchmark/eval/tests/test_paper_tables.py
    pytest benchmark/eval/tests/test_paper_tables.py   # also collects
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

from clinicare_core.paths import bootstrap

bootstrap(__file__, "report")
import paper_tables as ptab  # noqa: E402
import score_clinicare as sc  # noqa: E402

LACK = "INDETERMINATE_LACK_OF_DATA"
FAILS: list[str] = []

# task id -> (scenario, label frozen into the run)
TASKS = {"s1-a": ("s1", "YES"), "s1-b": ("s1", "NO"), "s2-a": ("s2", "YES"), "s2-b": ("s2", LACK)}
CORRECTED = {**{k: v[1] for k, v in TASKS.items()}, "s2-a": LACK}
# system -> verdict per task, and the tasks on which it sprang a MUST-NOT criterion
SYSTEMS = {
    "sysA": ({"s1-a": "YES", "s1-b": "NO", "s2-a": "NO", "s2-b": "YES"}, set()),
    "sysB": ({"s1-a": "YES", "s1-b": "YES", "s2-a": "YES", "s2-b": LACK}, {"s1-a"}),
}


def check(name: str, got, want) -> None:
    same = got == want
    if isinstance(got, float) and isinstance(want, (int, float)):
        same = abs(got - want) <= 1e-9
    assert same, f"{name}: expected {want!r}, got {got!r}"


def build(root: str) -> tuple[list[str], str, str]:
    """-> (job dirs, original cohort csv, corrected cohort csv)."""
    jobs = []
    for name, (verdicts, sprung) in SYSTEMS.items():
        job = os.path.join(root, name)
        jobs.append(job)
        for task, (scenario, gold) in TASKS.items():
            v = os.path.join(job, f"{task}__x1", "verifier")
            os.makedirs(v)
            pred = verdicts[task]
            reward = {
                "outcome_score": float(pred == gold),
                "outcome_label_parsed": 1,
                "report_present": 1,
            }
            trap = {"weight": "-1", "grade": "met" if task in sprung else "not met"}
            with open(os.path.join(v, "reward.json"), "w") as f:
                json.dump(reward, f)
            with open(os.path.join(v, "rubrics.json"), "w") as f:
                json.dump({"ground_truth_label": gold, "scenario_id": scenario}, f)
            with open(os.path.join(v, "grades_detail.json"), "w") as f:
                json.dump({"agent_label": pred, "process_graded": [trap]}, f)
    paths = []
    for fname, labels in (
        ("original.csv", {k: v[1] for k, v in TASKS.items()}),
        ("corrected.csv", CORRECTED),
    ):
        path = os.path.join(root, fname)
        paths.append(path)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task_id", "scenario_id", "params_json", "expected_label"])
            for task, label in labels.items():
                w.writerow([task, TASKS[task][0], "{}", label])
    return jobs, paths[0], paths[1]


def rows(path: str) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r[next(iter(r))]: r for r in csv.DictReader(f)}


def test_rereference():
    cohort = {"s2-a": (LACK, "s2")}
    t = {"pred": "YES", "score": 1, "gt": "YES", "scenario": None}
    check("flip reported", sc.rereference(t, "s2-a", cohort), True)
    check("label replaced", (t["gt"], t["score"], t["scenario"]), (LACK, 0, "s2"))
    # A verdict that was wrong and stays wrong is re-referenced without being a flip.
    t = {"pred": "NO", "score": 0, "gt": "YES", "scenario": "s2"}
    check("no flip", sc.rereference(t, "s2-a", cohort), False)
    # A task the cohort does not list keeps the label it ran with.
    t = {"pred": "YES", "score": 1, "gt": "YES", "scenario": "s1"}
    check("absent task", sc.rereference(t, "s1-a", cohort), None)
    check("absent task untouched", (t["gt"], t["score"]), ("YES", 1))
    # No report means no verdict, which is never correct, whatever the label.
    t = {"pred": None, "score": 0, "gt": "YES", "scenario": "s2"}
    sc.rereference(t, "s2-a", cohort)
    check("no verdict stays wrong", t["score"], 0)


def test_tables_on_two_cohorts():
    root = tempfile.mkdtemp()
    try:
        jobs, original, corrected = build(root)
        out = os.path.join(root, "tables")
        argv = sys.argv
        sys.argv = [
            "paper_tables.py",
            *jobs,
            "--out",
            out,
            "--cohort",
            f"original={original}",
            "--cohort",
            f"corrected={corrected}",
        ]
        try:
            check("exit code", ptab.main(), 0)
        finally:
            sys.argv = argv

        # Original labels: sysA is right on s1-a and s1-b (2/4); sysB on s1-a, s2-a and s2-b (3/4).
        # The one deferral case is s2-b: sysA commits (1/1), sysB defers (0/1).
        lv = rows(os.path.join(out, "label_versions.csv"))
        check("A acc original", lv["sysA"]["acc_original"], "50.0")
        check("B acc original", lv["sysB"]["acc_original"], "75.0")
        check("A overcommit original", lv["sysA"]["over_com_original"], "100.0")
        check("B overcommit original", lv["sysB"]["over_com_original"], "0.0")
        # Corrected labels: s2-a becomes a deferral case. sysA was already wrong on it; sysB's YES
        # is now wrong too (2/4), and counts as overcommitment (1 of the 2 deferral cases).
        check("A acc corrected", lv["sysA"]["acc_corrected"], "50.0")
        check("B acc corrected", lv["sysB"]["acc_corrected"], "50.0")
        check("A overcommit corrected", lv["sysA"]["over_com_corrected"], "100.0")
        check("B overcommit corrected", lv["sysB"]["over_com_corrected"], "50.0")
        check("B overabstain corrected", lv["sysB"]["over_abs_corrected"], "0.0")
        # sysB's sprung criterion sits on s1-a, a correct run: defect-free is 2/4 on the original
        # labels and 1/4 on the corrected ones, so the gap is 25 points on both.
        check("B defect-free original", lv["sysB"]["trap_adj_original"], "50.0")
        check("B defect-free corrected", lv["sysB"]["trap_adj_corrected"], "25.0")
        check("B gap corrected", lv["sysB"]["trap_gap_corrected"], "25.0")
        check("A gap corrected", lv["sysA"]["trap_gap_corrected"], "0.0")

        # Per scenario, on the LAST cohort: s1 is 100 and 50 (mean 75), s2 is 0 and 50 (mean 25),
        # and the hardest scenario comes first.
        with open(os.path.join(out, "per_scenario.csv"), newline="") as f:
            ps = list(csv.DictReader(f))
        check("scenario order", [r["scenario"] for r in ps], ["s2", "s1"])
        check(
            "s2 row",
            (ps[0]["n_cases"], ps[0]["mean"], ps[0]["sysA"], ps[0]["sysB"]),
            ("2", "25.0", "0.0", "50.0"),
        )
        check("s1 row", (ps[1]["mean"], ps[1]["sysA"], ps[1]["sysB"]), ("75.0", "100.0", "50.0"))

        lb = rows(os.path.join(out, "leaderboard_corrected.csv"))
        check("deferral support", (lb["sysA"]["n_defer"], lb["sysA"]["n_defn"]), ("2", "2"))
        # sysB on the corrected labels: lack-of-data recall is 1 of 2.
        check("B recall lack", lb["sysB"]["recall_lack"], "0.500")
    finally:
        shutil.rmtree(root)


def test_partial_overlap_without_deferral_cases():
    """Jobs {s1-a, s1-b, s2-a} and {s1-b, s2-a, s2-b} share two definitive cases: two of the four
    cases are left out, and the metrics that need a deferral case print n/a instead of crashing."""
    root = tempfile.mkdtemp()
    try:
        jobs, _, _ = build(root)
        shutil.rmtree(os.path.join(jobs[0], "s2-b__x1"))
        shutil.rmtree(os.path.join(jobs[1], "s1-a__x1"))
        out = os.path.join(root, "tables")
        proc = subprocess.run(
            [sys.executable, ptab.__file__, *jobs, "--out", out],
            capture_output=True,
            text=True,
            check=False,
        )
        check("partial overlap exit", (proc.returncode, proc.stderr[-300:]), (0, ""))
        check("both left-out cases counted", "2 case(s) missing" in proc.stdout, True)
        with open(os.path.join(out, "summary.txt")) as f:
            text = f.read()
        check("two common cases", "2 cases common to all" in text, True)
        check("empty range prints n/a", "n/a" in text, True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_env_overlay_reaches_the_scorer():
    """CLINICARE_GOLD_CSV is read at import, so it is exercised in a fresh interpreter."""
    root = tempfile.mkdtemp()
    try:
        jobs, _original, corrected = build(root)
        out = os.path.join(root, "scores.csv")
        script = os.path.join(os.path.dirname(os.path.abspath(sc.__file__)), "score_clinicare.py")
        env = {**os.environ, "CLINICARE_GOLD_CSV": corrected}
        env.pop("CLINICARE_REGRADE_ROOT", None)
        proc = subprocess.run(
            [sys.executable, script, *jobs, "--csv", out],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        check("scorer exit", proc.returncode, 0)
        by_job = {os.path.basename(r["job"]): r for r in rows(out).values()}
        check("B acc under overlay", float(by_job["sysB"]["acc"]), 50.0)
        check("B deferral support under overlay", by_job["sysB"]["n_defer"], "2")
        # Eight trials re-referenced; only sysB's s2-a changes from correct to incorrect.
        check(
            "overlay footer", "8 trials re-referenced, 1 changed correctness" in proc.stdout, True
        )
    finally:
        shutil.rmtree(root)


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except AssertionError as e:  # pytest sees the raise; run directly, list every test
                FAILS.append(f"{name}: {e}")
    for f in FAILS:
        print("FAIL", f)
    print(f"{'FAILED' if FAILS else 'ok'}: paper_tables ({len(FAILS)} failure(s))")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
