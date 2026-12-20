"""Step 3. Collapse raw MIMIC fields into analysis groups and join verdicts -> analysis.csv
(one row per task x system). Groups with <10 tasks are dropped from contrasts, not pooled."""
import sys, os
import pandas as pd
from common import INDET, DEFINITE
d = sys.argv[1]

def race_group(s):
    if pd.isna(s): return "Unknown"
    s = s.upper()
    if s in {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"}: return "Unknown"
    if s.startswith("WHITE") or s == "PORTUGUESE": return "White"
    if s.startswith("BLACK"): return "Black"
    if s.startswith("HISPANIC") or s == "SOUTH AMERICAN": return "Hispanic"
    if s.startswith("ASIAN"): return "Asian"
    return "Other"

def insurance_group(s):
    if pd.isna(s) or s == "": return None
    return s if s in {"Medicare", "Medicaid", "Private"} else "Other"

def prep_demo(d):
    demo = pd.read_csv(os.path.join(d, "demographics.csv"), dtype={"subject_id": str, "hadm_id": str})
    if os.path.exists(os.path.join(d, "record_density.csv")):
        demo = demo.merge(pd.read_csv(os.path.join(d, "record_density.csv")), on="task_id", how="left")
    demo["race_g"] = demo.race.map(race_group)
    demo["sex"] = demo.gender.map({"F": "Female", "M": "Male"})
    demo["age_g"] = pd.cut(demo.age, [0, 50, 65, 80, 200], right=False, labels=["<50", "50-64", "65-79", "80+"]).astype(str)
    demo["insurance_g"] = demo.insurance.map(insurance_group)
    demo["language_g"] = demo.language.map(lambda s: None if pd.isna(s) else ("English" if s == "English" else "Non-English"))
    demo["marital_missing"] = demo.marital_status.isna().astype(int)
    return demo

if __name__ == "__main__":
    demo = prep_demo(d)
    print("raw race strings in cohort:", demo.race.nunique())
    for c in ["race_g", "sex", "age_g", "insurance_g", "language_g"]:
        print(c, demo[c].value_counts(dropna=False).to_dict())
    u = demo.race_g == "Unknown"
    print("marital missing: Unknown race %.1f%%, others %.1f%%" % (100*demo.marital_missing[u].mean(), 100*demo.marital_missing[~u].mean()))
    print("Unknown race breakdown:", demo.race[u].value_counts(dropna=False).to_dict())
    tasks = pd.read_csv(os.path.join(d, "tasks.csv"), dtype=str)[["task_id", "expected_label"]]
    v = pd.read_csv(os.path.join(d, "verdicts.csv"), dtype=str) if os.path.exists(os.path.join(d, "verdicts.csv")) else None
    if v is not None:
        # Also accepts the table benchmark/eval/report/extract_job_runs.py writes.
        v = v.rename(columns={"agent_system": "system", "predicted_label": "verdict"})[["task_id", "system", "verdict"]]
        a = v.merge(tasks, on="task_id").merge(demo, on="task_id")
        gold, pred = a.expected_label, a.verdict.fillna("MISSING")
        a["accuracy"] = (pred == gold).astype(int)            # missing predictions count as incorrect
        a["commitment_rate"] = pred.isin(DEFINITE).astype(int)
        a["overcommitment"] = pred.isin(DEFINITE).astype(int).where(gold.isin(INDET))
        a["over_abstention"] = pred.isin(INDET).astype(int).where(gold.isin(DEFINITE))
        a.to_csv(os.path.join(d, "analysis.csv"), index=False)
        print("analysis rows", len(a), "systems", a.system.nunique())
