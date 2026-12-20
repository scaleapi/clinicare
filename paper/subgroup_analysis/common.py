"""Shared paths and helpers for the demographic subgroup analysis (see README.md: a reconstruction)."""
import os, json
import pandas as pd
# MIMIC-IV hosp module directory (patients.csv.gz, admissions.csv.gz, labevents.csv.gz).
MIMIC = os.environ.get("MIMIC_HOSP", "")
PATIENT_LEVEL = {"renal-trajectory", "frequent-admitter"}   # no single index admission (60 tasks)
INDET = {"INDETERMINATE_LACK_OF_DATA", "INDETERMINATE_MEDICAL_AMBIGUITY"}
DEFINITE = {"YES", "NO"}

def load_tasks(d):
    t = pd.read_csv(os.path.join(d, "tasks.csv"), dtype=str)
    p = t["params_json"].map(json.loads)
    for k in ["subject_id", "hadm_id", "note_id", "window_start", "window_end"]:
        t[k] = p.map(lambda x: x.get(k))
    return t
