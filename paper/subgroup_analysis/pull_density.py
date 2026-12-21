"""Step 2. Chart volume per task -> record_density.csv: lab rows and length of stay (hours) for the index
admission. Patient-level tasks take the patient's admissions that overlap the task window, or all of
the patient's admissions when the task has no window or none overlaps it, as pull_demo.py does.
Note counts would need MIMIC-IV-Note (discharge + radiology) and are not computed."""
import sys, os
import pandas as pd
from common import MIMIC, load_tasks
d = sys.argv[1]
demo = pd.read_csv(os.path.join(d, "demographics.csv"), dtype={"subject_id": str, "hadm_id": str})
adm = pd.read_csv(os.path.join(MIMIC, "admissions.csv.gz"), dtype={"subject_id": str, "hadm_id": str}, parse_dates=["admittime", "dischtime"])
win = load_tasks(d).set_index("task_id")[["window_start", "window_end"]]
subs = set(demo.subject_id)
adm = adm[adm.subject_id.isin(subs)]
adm["los_h"] = (adm.dischtime - adm.admittime).dt.total_seconds() / 3600
counts = []
for ch in pd.read_csv(os.path.join(MIMIC, "labevents.csv.gz"), usecols=["subject_id", "hadm_id"],
                      dtype={"subject_id": str, "hadm_id": str}, chunksize=5_000_000):
    ch = ch[ch.subject_id.isin(subs)].fillna({"hadm_id": ""})
    counts.append(ch.groupby(["subject_id", "hadm_id"]).size())
labs = pd.concat(counts).groupby(level=[0, 1]).sum().rename("n").reset_index()
out = []
for _, r in demo.iterrows():
    if r.demo_patient_level or pd.isna(r.hadm_id):
        a = adm[adm.subject_id == r.subject_id]
        ws, we = win.window_start.get(r.task_id), win.window_end.get(r.task_id)
        if ws and we:
            w = a[(a.admittime <= pd.Timestamp(we)) & (a.dischtime >= pd.Timestamp(ws))]
            a = w if len(w) else a
        hs = set(a.hadm_id)
    else:
        hs = {r.hadm_id}
    out.append({"task_id": r.task_id,
                "n_labs": int(labs.n[labs.hadm_id.isin(hs)].sum()),
                "los_h": float(adm.los_h[adm.hadm_id.isin(hs)].sum())})
pd.DataFrame(out).to_csv(os.path.join(d, "record_density.csv"), index=False)
print("wrote record_density.csv", len(out))
