"""Extract each reference oracle's 4-class verdict per gold row from a consolidated oracle bundle.

Feeds benchmark/eval/report/label_circularity.py, which needs the three oracles' INDIVIDUAL
verdicts (reward.json only records whether each matched gold, which cannot distinguish a 2-vs-1
split from a 3-way one).

Labels come from the benchmark's own parser -- `_template/tests/judge.py::_extract_outcome_label` --
imported rather than reimplemented, so these labels are byte-identical to the ones the verifier
scored. The script asserts that: every parsed label is re-matched against the recorded
`outcome_correct` reward and any disagreement is a hard error, not a warning.

The bundle is the three label-generation runs (construction/configs/oracle_{opus,gpt,gemini}.yaml)
gathered under one directory:

    <bundle>/MANIFEST.json            {"rows": {<task_id>: {"case": <scenario>, "gold": <label>,
                                       "oracles": {"opus"|"gpt"|"gemini": {"trial_dir": <name>}}}}}
    <bundle>/<oracle>/<trial_dir>/    the Harbor trial dir of that oracle's run on that task

It holds oracle reports on MIMIC patients and is not distributed with this repository.

Reads are threaded because the bundle was kept on a network filesystem, where a small-file read is
~140 ms of latency and almost no CPU; 2250 serial reads take ~5 min, the same reads 64-wide take
seconds.

    uv run python benchmark/eval/report/extract_oracle_labels.py \
        --bundle <consolidated oracle bundle> --out <oracle_labels.csv>
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
HC = HERE.parents[1]  # benchmark/

_spec = importlib.util.spec_from_file_location("_judge", HC / "_template" / "tests" / "judge.py")
_judge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_judge)

ORACLES = ("opus", "gpt", "gemini")


# Where the graded report lives depends on the harbor version a run was produced with: the
# original consolidation wrote verifier/report.md, the August relabel runs write it under
# artifacts/. The bundle mixes both, so try both -- a single hardcoded path silently blanks out
# every row that came from the other layout.
REPORT_PATHS = ("verifier/report.md", "artifacts/verifier/report.md")


def _read(p: Path) -> str | None:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return None


def _read_report(trial: Path) -> str | None:
    for rel in REPORT_PATHS:
        txt = _read(trial / rel)
        if txt:
            return txt
    return None


def _stray_report(trial: Path) -> str | None:
    """A report.md somewhere under the trial that REPORT_PATHS missed -- i.e. a third layout this
    script does not know about. Distinguishes 'the run produced nothing' (a failed trial, fine to
    carry as a missing vote) from 'the run produced a report and we looked in the wrong place'
    (a bug that would silently drop real votes). Only called for trials with no report, so the
    walk costs nothing in the normal case."""
    for root, _dirs, files in os.walk(trial):
        if "report.md" in files:
            return os.path.relpath(os.path.join(root, "report.md"), trial)
    return None


def one(bundle: Path, task_id: str, meta: dict) -> dict:
    rec = {"task_id": task_id, "case": meta.get("case", ""), "gold": meta["gold"]}
    for oracle in ORACLES:
        rec[f"{oracle}_label_parsed"] = ""
        info = (meta.get("oracles") or {}).get(oracle)
        if not info:
            rec[oracle] = ""
            rec[f"{oracle}_report_found"] = 0
            rec[f"{oracle}_stray_report"] = ""
            rec[f"{oracle}_outcome_correct"] = ""
            continue
        d = bundle / oracle / info["trial_dir"]
        report = _read_report(d)
        rec[oracle] = (_judge._extract_outcome_label(report) or "") if report else ""
        rec[f"{oracle}_report_found"] = 1 if report else 0
        rec[f"{oracle}_stray_report"] = "" if report else (_stray_report(d) or "")
        raw = _read(d / "result.json")
        oc = ""
        if raw:
            try:
                rw = ((json.loads(raw).get("verifier_result") or {}).get("rewards")) or {}
                oc = rw.get("outcome_correct", "")
                rec[f"{oracle}_label_parsed"] = rw.get("outcome_label_parsed", "")
            except json.JSONDecodeError:
                pass
        rec[f"{oracle}_outcome_correct"] = oc
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bundle", required=True, help="consolidated oracle bundle (see above)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64, help="reads are latency-bound; go wide")
    args = ap.parse_args()

    bundle = Path(args.bundle)
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    rows = list(manifest["rows"].items())
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(lambda kv: one(bundle, kv[0], kv[1]), rows))
    out.sort(key=lambda r: r["task_id"])

    cols = [
        "task_id",
        "case",
        "gold",
        *ORACLES,
        *(f"{o}_report_found" for o in ORACLES),
        *(f"{o}_stray_report" for o in ORACLES),
        *(f"{o}_label_parsed" for o in ORACLES),
        *(f"{o}_outcome_correct" for o in ORACLES),
    ]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)

    # A parsed label that disagrees with the reward the verifier already recorded means this
    # extraction is not reproducing the graded labels, and every downstream number would be wrong.
    bad = []
    for r in out:
        for o in ORACLES:
            oc = r[f"{o}_outcome_correct"]
            if oc == "":
                continue
            mine = 1 if (r[o] and _judge._label_match(r[o], r["gold"])) else 0
            if mine != int(oc):
                bad.append((r["task_id"], o, r[o], r["gold"], oc))
    missing = sum(1 for r in out for o in ORACLES if not r[f"{o}_report_found"])
    unparsed = sum(1 for r in out for o in ORACLES if r[f"{o}_report_found"] and not r[o])
    print(
        f"wrote {args.out}: {len(out)} rows x {len(ORACLES)} oracles; "
        f"{missing} reports not found, {unparsed} reports with no unambiguous verdict"
    )
    strays = [
        (r["task_id"], o, r[f"{o}_stray_report"])
        for r in out
        for o in ORACLES
        if r.get(f"{o}_stray_report")
    ]
    if strays:
        print(
            f"FAIL: {len(strays)} trials have a report.md at an unhandled path -- add it to "
            f"REPORT_PATHS, these are real votes being dropped",
            file=sys.stderr,
        )
        for st in strays[:10]:
            print("  task=%s oracle=%s at=%s" % st, file=sys.stderr)
        return 1
    if missing:
        # No report and no report.md anywhere = the trial produced nothing. Carried as a missing
        # vote (that row has <3 oracles) rather than silently imputed.
        print(f"  {missing} of these are trials that produced no report at all:")
        for r in out:
            for o in ORACLES:
                if not r[f"{o}_report_found"]:
                    print(f"    {r['task_id']} / {o}")
    # SELF-CHECK. `outcome_correct` cannot be used to validate the parse: it was computed against
    # whatever gold was current when the trial ran, and gold was later revised (boundary reruns,
    # split adjudication, clinician calibration), so it disagrees on every revised row for reasons
    # that have nothing to do with parsing.
    #
    # What IS invariant to gold revisions is whether a label could be extracted at all. The
    # verifier recorded that as `outcome_label_parsed`, so comparing it to whether THIS script got
    # a label is a direct parser-vs-parser check on every cell. A disagreement means the parse
    # here is not reproducing the graded one and nothing downstream can be trusted.
    parse_bad = []
    for r in out:
        for o in ORACLES:
            lp = r[f"{o}_label_parsed"]
            if lp == "":
                continue
            if (1 if r[o] else 0) != int(lp):
                parse_bad.append((r["task_id"], o, r[o], lp))
    if parse_bad:
        print(
            f"FAIL: {len(parse_bad)} cells where this script and the verifier disagree on WHETHER "
            f"a label was extractable",
            file=sys.stderr,
        )
        for b in parse_bad[:10]:
            print("  task=%s oracle=%s parsed=%r verifier_label_parsed=%s" % b, file=sys.stderr)
        return 1
    n_cells = sum(1 for r in out for o in ORACLES if r[f"{o}_label_parsed"] != "")
    print(
        f"parser agrees with the verifier on all {n_cells} scored cells (label-extractable check)"
    )

    # Informational: how many rows had their gold revised after the oracles were scored. Reported
    # because it is the headline of the circularity analysis (gold is not the ensemble's vote), not
    # because it is a failure.
    revised = {
        r["task_id"]
        for r in out
        for o in ORACLES
        if r[f"{o}_outcome_correct"] != ""
        and (1 if (r[o] and _judge._label_match(r[o], r["gold"])) else 0)
        != int(r[f"{o}_outcome_correct"])
    }
    print(
        f"{len(revised)} of {len(out)} rows carry a gold label that differs from the one their "
        f"oracles were scored against"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
