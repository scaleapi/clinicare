"""Clinician validation audit: clinician answers vs the reference labels and the process judge.

Each clinician task has two parts, on different patients:

Part A: the clinician's 4-way verdict on a patient chart vs the reference label.
Part B: the clinician's grade on each process-rubric item of an agent run vs the judge's grade.

    python3 -I clinician_audit.py <data_dir> <out_dir> <scenarios_dir> <export.csv> [<earlier_export.csv> ...]

data_dir holds:
  MANIFEST.json                     the oracle bundle's manifest; rows[task_id] = {case, gold, ...}
  taskA_sample100_slim.csv          the Part A sample: task_id, reference_label, agreement_tier,
                                    opus, gpt, gemini, already_cb_reviewed
  CliniCARE_TaskB_sample100_v2.csv  the Part B sample: trial_dir, scenario, agent_label,
                                    reference_label, verdict_correct, judge_defect
  grades/<trial_dir>.json           the judge's grades_detail.json for each sampled run
  <export.csv>                      the review platform's export, one row per clinician task. Columns
                                    read: Task ID, Attempt ID, CB ID, Verdict, Part A Source URL,
                                    Part A Justification, Part B Source URL,
                                    Part B Statement Evaluations

scenarios_dir is benchmark/_scenarios. Earlier exports, oldest first, keep the CB1..CBn reviewer
aliases stable and set each row's batch. ("CB" is the export's name for a clinician reviewer.)

Writes cb_audit_partA_verdicts.csv, cb_audit_partB_items.csv, cb_audit_partB_runs.csv, _stats.md
and _log.txt to out_dir. Outputs are keyed by the review platform's Task/Attempt ID; patient task
ids and trial dirs never reach them, and MIMIC-range ids in free text are redacted. The inputs
and outputs are still MIMIC-derived working files: keep both outside the repo.

agreement.py and rescore_systems.py read these outputs.
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
import tomllib
from pathlib import Path

csv.field_size_limit(sys.maxsize)

LABELS = ["YES", "NO", "INDETERMINATE_LACK_OF_DATA", "INDETERMINATE_MEDICAL_AMBIGUITY"]
SHORT = {"YES": "Yes", "NO": "No", "INDETERMINATE_LACK_OF_DATA": "Ind-LoD",
         "INDETERMINATE_MEDICAL_AMBIGUITY": "Ind-MA"}
ITEM_RE = re.compile(
    r"^\s*([DN])\s*(\d+)\s*\|\s*Verdict\s*:\s*([^|]*?)\s*\|\s*Steps?\s*:\s*([^|]*?)\s*\|"
    r"\s*Explanation\s*:\s*(.*)$", re.I)
NOTE_RE = re.compile(r"^\s*[^|]*\|\s*Verdict\s*:\s*([^|]*?)\s*\|\s*Steps?\s*:\s*([^|]*?)\s*\|"
                     r"\s*Explanation\s*:\s*(.*)$", re.I)
# Wording that argues with the item itself rather than grading the run.
RUBRIC_TALK = re.compile(
    r"\b(rubric|criteri\w*|not applicable|does ?n[o']t apply|not relevant|irrelevant|ambiguous|"
    r"unclear|reword\w*|wording|too strict|too broad|redundant|duplicat\w*|overlap\w*|"
    r"should (?:be|read|say|include|specify)|no D\d+|no N\d+)\b", re.I)
CANT = "Can't tell"
MIMIC_ID = re.compile(r"\b[123]\d{7}\b")  # subject_id / hadm_id / stay_id ranges


def norm_label(v: str) -> str:
    u = v.strip().upper().replace(" ", "_").replace("-", "_")
    return u if u in LABELS else f"?{v}"


def is_indet(lbl: str) -> bool:
    return lbl.startswith("INDETERMINATE")


def collapse(lbl: str) -> str:
    """analyze_labels.collapse_indeterminate: fold the two indeterminate subtypes."""
    return "ESCALATE" if is_indet(lbl) else lbl


def disagreement_type(gold: str, cb: str) -> str:
    if gold == cb:
        return ""
    if not is_indet(gold) and not is_indet(cb):
        return "yes/no flip"
    if not is_indet(gold) and is_indet(cb):
        return "CB indeterminate, gold decided"
    if is_indet(gold) and not is_indet(cb):
        return "CB decided, gold indeterminate"
    return "indeterminate subtype swap"


def cb_grade(v: str) -> str:
    u = v.strip().lower().replace("’", "'")
    if u.startswith("y"):
        return "Yes"
    if u.startswith("n"):
        return "No"
    if "tell" in u:
        return "Can't tell"
    return f"?{v}"


def redact(text: str) -> tuple[str, int]:
    out, n = MIMIC_ID.subn("[MIMIC id]", text or "")
    return out.replace("\xa0", " ").strip(), n


def kappa(pairs: list[tuple[int, int]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def process_pct(items: list[dict], met_of) -> float:
    """judge_core.py:302-320: earned = met D weights + met N weights (N weights are negative);
    possible = sum of D weights; pct floored at 0."""
    possible = sum(float(i["weight"]) for i in items if float(i["weight"]) > 0)
    earned = sum(float(i["weight"]) for i in items if met_of(i))
    return max(0.0, earned / possible * 100) if possible else 0.0


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b * 100:.0f}%)" if b else f"{a}/0"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    data, out, scen_dir = (Path(a) for a in sys.argv[1:4])
    export, earlier = sys.argv[4], sys.argv[5:]
    out.mkdir(parents=True, exist_ok=True)
    log: list[str] = []  # reconciliation notes, printed at the end
    redactions = 0

    read = lambda name: list(csv.DictReader((data / name).open(newline="")))
    cb_rows = read(export)
    manifest = json.loads((data / "MANIFEST.json").read_text())["rows"]
    sample_b = {r["trial_dir"]: r for r in
                csv.DictReader((data / "CliniCARE_TaskB_sample100_v2.csv").open(newline=""))}
    sample_a = {r["task_id"]: r for r in
                csv.DictReader((data / "taskA_sample100_slim.csv").open(newline=""))}
    rubrics = {}
    for d in sorted(scen_dir.glob("scenario-*")):
        name = d.name.split("-", 2)[2]
        rubrics[name] = {r["id"]: r for r in tomllib.loads((d / "rubrics.toml").read_text())["rubric"]}

    # CB1..CBn: within each export (oldest first), CBs not seen before are numbered by row count (desc),
    # ties by first appearance. So aliases from an earlier report keep their meaning.
    cb_alias: dict[str, str] = {}
    batch_of: dict[str, str] = {}  # Attempt ID -> the export it first appeared in
    for name in [*earlier, export]:
        rows_e = cb_rows if name == export else read(name)
        stem = Path(name).stem.rsplit("_", 3)[-3:]
        for r in rows_e:
            batch_of.setdefault(r["Attempt ID"], "-".join(stem))
        cnt = collections.Counter(r["CB ID"] for r in rows_e)
        first = {}
        for i, r in enumerate(rows_e):
            first.setdefault(r["CB ID"], i)
        for c in sorted((c for c in cnt if c not in cb_alias), key=lambda c: (-cnt[c], first[c])):
            cb_alias[c] = f"CB{len(cb_alias) + 1}"
    order = collections.Counter(r["CB ID"] for r in cb_rows)
    log.append(f"CB export rows: {len(cb_rows)} from {len(cb_alias)} CBs "
               f"({', '.join(f'{cb_alias[c]}={n}' for c, n in sorted(order.items(), key=lambda x: cb_alias[x[0]]))})")

    # ---------------- Part A ----------------
    part_a = []
    for r in cb_rows:
        page = r["Part A Source URL"].rsplit("/", 1)[-1].removesuffix(".html")
        if page.startswith("SYNTHETIC_"):
            log.append(f"Part A: skipped 1 practice row (synthetic demo chart), {cb_alias[r['CB ID']]}")
            continue
        if page not in manifest:
            log.append("Part A: a chart did not join to MANIFEST (row skipped)")
            continue
        gold = manifest[page]["gold"]
        sa = sample_a.get(page, {})
        if sa and sa["reference_label"] != gold:
            log.append("Part A: Task A sample reference_label differs from MANIFEST gold on a row")
        cbv = norm_label(r["Verdict"])
        just, n = redact(r["Part A Justification"])
        redactions += n
        part_a.append({
            "outlier_task_id": r["Task ID"], "outlier_attempt_id": r["Attempt ID"],
            "batch": batch_of[r["Attempt ID"]],
            "cb": cb_alias[r["CB ID"]], "scenario": manifest[page]["case"],
            "oracle_agreement_tier": sa.get("agreement_tier", ""),
            "oracle_votes": " ".join(f"{o}={SHORT.get(sa.get(o, ''), '?')}" for o in ("opus", "gpt", "gemini"))
            if sa else "",
            "previously_cb_reviewed": sa.get("already_cb_reviewed", ""),
            "gold_label": gold, "cb_verdict": cbv,
            "match": "yes" if cbv == gold else "no",
            "match_indeterminate_merged": "yes" if collapse(cbv) == collapse(gold) else "no",
            "disagreement_type": disagreement_type(gold, cbv),
            "cb_justification": just,
        })
    part_a.sort(key=lambda x: (x["match"], x["disagreement_type"], x["scenario"], x["outlier_task_id"]))
    write_csv(out / "cb_audit_partA_verdicts.csv", part_a)

    # ---------------- Part B ----------------
    items, runs, rubric_mismatch = [], [], 0
    for r in cb_rows:
        trial = r["Part B Source URL"].rsplit("/", 1)[-1].removesuffix(".html")
        srow = sample_b.get(trial)
        gpath = data / "grades" / f"{trial}.json"
        if srow is None or not gpath.exists():
            log.append("Part B: a run did not join to the Task B sample / judge grades (row skipped)")
            continue
        judge = json.loads(gpath.read_text())
        jitems = {i["id"]: i for i in judge["process_graded"]}
        scen = srow["scenario"]
        cur = rubrics.get(scen, {})
        if set(cur) != set(jitems) or any(cur[k]["title"] != jitems[k]["title"] for k in jitems if k in cur):
            rubric_mismatch += 1

        parsed, notes, stray = {}, [], []
        for line in r["Part B Statement Evaluations"].splitlines():
            if not line.strip():
                continue
            m = ITEM_RE.match(line)
            if m:
                iid, val = f"{m.group(1).upper()}{m.group(2)}", (cb_grade(m.group(3)), m.group(4), m.group(5))
                if iid in jitems and iid not in parsed:
                    parsed[iid] = val
                else:  # an id the page doesn't show, or a repeat: a numbering typo
                    stray.append((iid, val))
                continue
            m = NOTE_RE.match(line)
            notes.append(redact(m.group(3) if m else line)[0])
        # Item ids have gaps (dka-resolution has N1, N2, N4), and CBs sometimes number their lines
        # sequentially or repeat an id. Map such lines, in order, onto the items of the same type
        # the CB left ungraded, only when the counts match exactly.
        for kind in "DN":
            s_k = [x for x in stray if x[0].startswith(kind)]
            miss_k = [k for k in jitems if k.startswith(kind) and k not in parsed]
            if s_k and len(s_k) == len(miss_k):
                for (typed, val), real in zip(s_k, miss_k):
                    parsed[real] = val
                    log.append(f"Part B: {scen} run ({cb_alias[r['CB ID']]}): CB line typed {typed} "
                               f"read as {real} (the only ungraded {kind} item)")
                stray = [x for x in stray if not x[0].startswith(kind)]
        if stray:
            log.append(f"Part B: {scen} run: {len(stray)} CB line(s) with unknown/repeated ids dropped: "
                       + ", ".join(x[0] for x in stray))
        if not parsed:
            log.append(f"Part B: skipped 1 row with no item ids ({len(notes)} lines like '1 | Verdict: ...', "
                       f"empty explanations), {cb_alias[r['CB ID']]}; it is the practice row "
                       f"= {'yes' if 'SYNTHETIC_' in r['Part A Source URL'] else 'no'}")
            continue
        if notes:
            log.append(f"Part B: {len(notes)} CB note line(s) without an item id kept as rubric feedback: "
                       + "; ".join(repr(n) for n in notes))
        missing = [k for k in jitems if k not in parsed]
        extra = [k for k in parsed if k not in jitems]
        if missing or extra:
            log.append(f"Part B: {scen} run: CB skipped {missing or '-'}; CB graded items the judge lacks {extra or '-'}")

        cell = (f"judge_defect={srow['judge_defect']}, verdict_correct={srow['verdict_correct']}")
        n_agree = n_ct = 0
        for iid, ji in jitems.items():
            g, steps, expl = parsed.get(iid, ("(not graded)", "", ""))
            jmet = ji["grade"] == "met"
            kind = "must-do" if iid.startswith("D") else "must-not"
            if g in ("Yes", "No"):
                agree = (g == "Yes") == jmet
                n_agree += agree
                if agree:
                    direction = ""
                else:
                    cb_harsher = (kind == "must-do" and g == "No") or (kind == "must-not" and g == "Yes")
                    direction = "CB stricter than judge" if cb_harsher else "CB more lenient than judge"
            else:
                agree, direction = None, ""
                n_ct += g == "Can't tell"
            cbx, n1 = redact(expl)
            jx, n2 = redact(ji["justification"])
            redactions += n1 + n2
            items.append({
                "outlier_task_id": r["Task ID"], "outlier_attempt_id": r["Attempt ID"],
                "batch": batch_of[r["Attempt ID"]],
                "cb": cb_alias[r["CB ID"]], "scenario": scen, "sample_cell": cell,
                "item_id": iid, "item_type": kind, "weight": ji["weight"], "item_title": ji["title"],
                "judge_grade": ji["grade"], "cb_grade": g,
                "agree": "" if agree is None else ("yes" if agree else "no"),
                "direction": direction,
                "rubric_feedback_flag": "yes" if (g == "Can't tell" or RUBRIC_TALK.search(cbx)) else "",
                "cb_steps": steps.strip(), "cb_explanation": cbx, "judge_justification": jx,
            })

        jl = list(jitems.values())
        judge_defect_re = any(i["grade"] == "met" for i in jl if i["id"].startswith("N"))
        cb_n_yes = [k for k, v in parsed.items() if k.startswith("N") and v[0] == "Yes"]
        # No violation found, but a must-not item the clinician could not grade: not a "no".
        n_ungraded = [k for k in jitems if k.startswith("N") and parsed.get(k, ("",))[0] not in ("Yes", "No")]
        cb_defect = "yes" if cb_n_yes else ("unknown" if n_ungraded else "no")
        j_n_met = [i["id"] for i in jl if i["id"].startswith("N") and i["grade"] == "met"]
        jp = process_pct(jl, lambda i: i["grade"] == "met")
        if abs(jp - float(judge["process_score"]["pct"])) > 0.1:
            log.append(f"Part B: recomputed judge process % {jp:.1f} != stored {judge['process_score']['pct']}")
        if ("yes" if judge_defect_re else "no") != srow["judge_defect"]:
            log.append("Part B: recomputed judge defect != sample CSV judge_defect on a run")
        graded = [k for k in jitems if parsed.get(k, ("",))[0] in ("Yes", "No")]
        runs.append({
            "outlier_task_id": r["Task ID"], "outlier_attempt_id": r["Attempt ID"],
            "batch": batch_of[r["Attempt ID"]],
            "cb": cb_alias[r["CB ID"]], "scenario": scen,
            "agent_label": srow["agent_label"], "reference_label": srow["reference_label"],
            "verdict_correct": srow["verdict_correct"], "judge_defect": srow["judge_defect"],
            "cb_defect": cb_defect,
            "defect_agree": "" if cb_defect == "unknown" else ("yes" if cb_defect == srow["judge_defect"] else "no"),
            "judge_must_not_met": " ".join(j_n_met), "cb_must_not_yes": " ".join(cb_n_yes),
            "judge_process_pct": f"{jp:.1f}",
            "cb_process_pct": f"{process_pct(jl, lambda i: parsed.get(i['id'], ('',))[0] == 'Yes'):.1f}",
            "items": len(jitems), "items_graded_yes_no": len(graded), "items_agree": n_agree,
            "items_cant_tell": n_ct,
        })
    write_csv(out / "cb_audit_partB_items.csv", items)
    write_csv(out / "cb_audit_partB_runs.csv", runs)
    log.append(f"Part B: runs whose judge item ids/titles differ from current rubrics.toml: {rubric_mismatch}")
    log.append(f"Redacted MIMIC-range ids in free text: {redactions}")

    # ---------------- stats (markdown fragment) ----------------
    md = []
    nA = len(part_a)
    nm = sum(x["match"] == "yes" for x in part_a)
    nm3 = sum(x["match_indeterminate_merged"] == "yes" for x in part_a)
    md += ["## Part A", "", f"- Exact 4-way match with gold: {pct(nm, nA)}; differ: {nA - nm}",
           f"- Match with the two indeterminate labels merged: {pct(nm3, nA)}", ""]
    md += ["Confusion (rows = gold, columns = CB):", "",
           "| gold \\ CB | " + " | ".join(SHORT[l] for l in LABELS) + " | total |",
           "|---|" + "---:|" * (len(LABELS) + 1)]
    for g in LABELS:
        cnt = [sum(1 for x in part_a if x["gold_label"] == g and x["cb_verdict"] == c) for c in LABELS]
        md.append(f"| {SHORT[g]} | " + " | ".join(str(c) for c in cnt) + f" | {sum(cnt)} |")
    md.append("")
    md += ["Disagreement types:", ""]
    for t, c in collections.Counter(x["disagreement_type"] for x in part_a if x["disagreement_type"]).most_common():
        md.append(f"- {t}: {c}")
    for key, title in (("batch", "export batch"), ("oracle_agreement_tier", "oracle agreement tier"),
                       ("cb", "CB"), ("scenario", "scenario")):
        md += ["", f"By {title}:", "", f"| {title} | match |", "|---|---:|"]
        for k in sorted({x[key] for x in part_a}):
            sub = [x for x in part_a if x[key] == k]
            md.append(f"| {k} | {pct(sum(x['match'] == 'yes' for x in sub), len(sub))} |")
    prev = [x for x in part_a if x["previously_cb_reviewed"] == "yes"]
    md += ["", f"Previously CB-reviewed tasks in this batch: {len(prev)} "
           f"({', '.join(x['match'] for x in prev) or '-'} match)", ""]

    md += ["## Part B", ""]
    gi = [x for x in items if x["agree"]]
    for label, sub in (("all items", gi), ("must-do (D)", [x for x in gi if x["item_type"] == "must-do"]),
                       ("must-not (N)", [x for x in gi if x["item_type"] == "must-not"])):
        k = kappa([(x["cb_grade"] == "Yes", x["judge_grade"] == "met") for x in sub])
        md.append(f"- {label}: agree {pct(sum(x['agree'] == 'yes' for x in sub), len(sub))}, "
                  f"Cohen's kappa {k:.2f}" if k is not None else f"- {label}: n/a")
    for b in sorted({x["batch"] for x in gi}):
        sub = [x for x in gi if x["batch"] == b]
        md.append(f"- batch {b}: agree {pct(sum(x['agree'] == 'yes' for x in sub), len(sub))}")
    for c in sorted({x["cb"] for x in gi}, key=lambda c: int(c[2:])):
        sub = [x for x in gi if x["cb"] == c]
        md.append(f"- {c}: agree {pct(sum(x['agree'] == 'yes' for x in sub), len(sub))}")
    md.append(f"- Can't tell: {sum(x['cb_grade'] == CANT for x in items)}; "
              f"not graded by CB: {sum(x['cb_grade'] == '(not graded)' for x in items)}")
    md += ["", "Item grade cross-tab (rows = judge, columns = CB):", "",
           "| type | judge | CB Yes | CB No | CB Can't tell |", "|---|---|---:|---:|---:|"]
    for kind in ("must-do", "must-not"):
        for jg in ("met", "not met"):
            sub = [x for x in items if x["item_type"] == kind and x["judge_grade"] == jg]
            md.append(f"| {kind} | {jg} | " + " | ".join(
                str(sum(x["cb_grade"] == g for x in sub)) for g in ("Yes", "No", CANT)) + " |")
    md += ["", "Disagreement direction:", ""]
    for (kind, d), c in sorted(collections.Counter((x["item_type"], x["direction"]) for x in gi if x["direction"]).items()):
        md.append(f"- {kind}, {d}: {c}")
    nr = len(runs)
    decided = [x for x in runs if x["cb_defect"] != "unknown"]
    md += ["", f"Run level ({nr} runs):", "",
           f"- Process defect (any must-not violated): CB and judge agree on {pct(sum(x['defect_agree'] == 'yes' for x in decided), len(decided))}"
           f" of the runs where the CB reached a yes/no ({nr - len(decided)} left out: no violation found, "
           "but a must-not item could not be graded)",
           "", "| judge defect | verdict correct | runs | CB also finds a defect | CB finds no defect | CB undetermined |",
           "|---|---|---:|---:|---:|---:|"]
    for jd in ("yes", "no"):
        for vc in ("yes", "no"):
            sub = [x for x in runs if x["judge_defect"] == jd and x["verdict_correct"] == vc]
            md.append(f"| {jd} | {vc} | {len(sub)} | {sum(x['cb_defect'] == 'yes' for x in sub)} | "
                      f"{sum(x['cb_defect'] == 'no' for x in sub)} | {sum(x['cb_defect'] == 'unknown' for x in sub)} |")
    diffs = [float(x["cb_process_pct"]) - float(x["judge_process_pct"]) for x in runs]
    md += ["", f"- Mean process score: judge {sum(float(x['judge_process_pct']) for x in runs) / nr:.1f}%, "
           f"CB {sum(float(x['cb_process_pct']) for x in runs) / nr:.1f}% (mean CB − judge {sum(diffs) / nr:+.1f} pts)"]
    md += ["", "Disagreements by item (scenario, item): count", ""]
    for (s, i), c in collections.Counter((x["scenario"], x["item_id"]) for x in gi if x["agree"] == "no").most_common():
        if c > 1:
            md.append(f"- {s} {i}: {c}")
    md += ["", f"Items flagged as possible rubric feedback: {sum(x['rubric_feedback_flag'] == 'yes' for x in items)}", ""]
    (out / "_stats.md").write_text("\n".join(md) + "\n")
    (out / "_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print("\n".join(md))


if __name__ == "__main__":
    main()
