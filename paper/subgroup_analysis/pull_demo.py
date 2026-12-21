"""Step 1. Join each task to MIMIC-IV patients/admissions -> demographics.csv (one row per task).
Admission-level fields (race, insurance, language, marital_status) come from the index admission.
Patient-level tasks take the patient's modal value across admissions, restricted to the task window if given,
except marital status, which is left empty for them, and age, which is taken at the patient's last admission.
Note-scoped tasks carry hadm_id but no subject_id; recover subject_id from the admission."""
import sys, os
import pandas as pd
from common import MIMIC, PATIENT_LEVEL, load_tasks
d = sys.argv[1]
t = load_tasks(d)
pat = pd.read_csv(os.path.join(MIMIC, "patients.csv.gz"), dtype={"subject_id": str})
adm = pd.read_csv(os.path.join(MIMIC, "admissions.csv.gz"), dtype={"subject_id": str, "hadm_id": str},
                  parse_dates=["admittime", "dischtime"])
h2s = adm.set_index("hadm_id")["subject_id"]
t["subject_id"] = t["subject_id"].fillna(t["hadm_id"].map(h2s))
FIELDS = ["race", "insurance", "language", "marital_status"]
rows = []
for _, r in t.iterrows():
    out = {"task_id": r.task_id, "scenario_id": r.scenario_id, "subject_id": r.subject_id, "hadm_id": r.hadm_id}
    if r.scenario_id in PATIENT_LEVEL or pd.isna(r.hadm_id):
        a = adm[adm.subject_id == r.subject_id]
        if r.window_start and r.window_end:
            w = a[(a.admittime <= pd.Timestamp(r.window_end)) & (a.dischtime >= pd.Timestamp(r.window_start))]
            a = w if len(w) else a
        for f in FIELDS:
            m = a[f].mode(dropna=True)
            out[f] = m.iloc[0] if len(m) else None
        # Marital status is read from the index admission only, and these cases have none.
        out["marital_status"] = None
        # Age is taken at the patient's last admission.
        out["admittime"] = adm[adm.subject_id == r.subject_id].admittime.max()
        out["demo_patient_level"] = True
    else:
        a = adm[adm.hadm_id == r.hadm_id].iloc[0]
        for f in FIELDS: out[f] = a[f]
        out["admittime"] = a.admittime
        out["demo_patient_level"] = False
    rows.append(out)
demo = pd.DataFrame(rows).merge(pat[["subject_id", "gender", "anchor_age", "anchor_year"]], on="subject_id", how="left")
# age at the index admission (last admission for patient-level tasks) under MIMIC date shifting
demo["age"] = demo.anchor_age + (pd.to_datetime(demo.admittime).dt.year - demo.anchor_year)
demo.to_csv(os.path.join(d, "demographics.csv"), index=False)
print(f"tasks {len(demo)}  patients {demo.subject_id.nunique()}  admissions {demo.hadm_id.nunique()}")
for c in ["race", "gender", "age", "insurance", "language"]:
    print(f"coverage {c}: {demo[c].notna().sum()}/{len(demo)}")
