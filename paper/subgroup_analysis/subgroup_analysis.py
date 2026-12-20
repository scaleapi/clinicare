"""Step 4. Main tables. For each outcome x attribute: raw rates (intervals clustered on the case), adjusted risk differences
(LPM, cluster-robust CIs) and MDEs under three specifications, odds ratios (logit), and the 20 omnibus
joint Wald tests, Holm-corrected. Writes subgroup_effects.csv, omnibus_tests.csv, level_effects_holm.csv."""
import sys, os
import numpy as np, pandas as pd
from stats_core import SPECS, REF, Z80, usable, lpm, logit, wald, cluster_ci, holm
d = sys.argv[1]; T = os.path.join(d, "tables"); os.makedirs(T, exist_ok=True)
a = pd.read_csv(os.path.join(d, "analysis.csv"), dtype={"subject_id": str})
OUTCOMES = ["accuracy", "overcommitment", "commitment_rate", "over_abstention"]
rows, omni = [], []
for o in OUTCOMES:
    for attr in REF:
        s, dropped = usable(a, attr, o)
        if REF[attr] not in set(s[attr]): continue
        raw = s.groupby(attr)[o].agg(["sum", "count"])
        for spec in SPECS:
            m, names = lpm(s, o, attr, spec)
            mp, _ = lpm(s, o, attr, spec, cluster="subject_id")     # sensitivity: cluster on patient
            lg, lnames = logit(s, o, attr, spec)
            for n in names:
                lvl = n.split("[T.")[1].rstrip("]")
                # every case is answered by all systems, so the raw interval is clustered on the case too
                lo, hi = cluster_ci(s.loc[s[attr] == lvl, o], s.loc[s[attr] == lvl, "task_id"])
                rows.append(dict(outcome=o, attribute=attr, level=lvl, reference=REF[attr], spec=spec,
                                 n_tasks=s[s[attr] == lvl].task_id.nunique(),
                                 n_tasks_ref=s[s[attr] == REF[attr]].task_id.nunique(),
                                 raw_rate=raw.loc[lvl, "sum"] / raw.loc[lvl, "count"], raw_lo=lo, raw_hi=hi,
                                 rd_pp=100*m.params[n], rd_lo=100*m.conf_int().loc[n, 0], rd_hi=100*m.conf_int().loc[n, 1],
                                 p=m.pvalues[n], p_patient_cluster=mp.pvalues[n], mde_pp=100*Z80*m.bse[n],
                                 odds_ratio=np.exp(lg.params[n]) if lg is not None and n in lg.params else np.nan,
                                 levels_dropped_thin=";".join(dropped)))
            if spec == "scenario+model":       # omnibus family: one joint test per outcome x attribute
                stat, df_, p = wald(lg, lnames) if lg is not None else wald(m, names)
                omni.append(dict(outcome=o, attribute=attr, chi2=stat, df=df_, p=p,
                                 estimator="logit" if lg is not None else "lpm"))
eff = pd.DataFrame(rows); om = pd.DataFrame(omni)
om["p_holm"] = holm(om.p)
lv = eff[eff.spec == "scenario+model"].copy(); lv["p_holm"] = holm(lv.p)
eff.to_csv(os.path.join(T, "subgroup_effects.csv"), index=False)
om.sort_values("p").to_csv(os.path.join(T, "omnibus_tests.csv"), index=False)
lv.to_csv(os.path.join(T, "level_effects_holm.csv"), index=False)
print(om.sort_values("p").head(5).to_string(index=False))
print("omnibus surviving Holm:", int((om.p_holm < 0.05).sum()), "of", len(om))
