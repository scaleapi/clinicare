"""Step 5. Age as a continuous per-decade trend, case-mix balance by race group (why unadjusted !=
adjusted), per-system subgroup gaps, and the asymptotic subgroup x system interaction tests."""
import sys, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from stats_core import SPECS, REF, usable, lpm, wald, term
d = sys.argv[1]; T = os.path.join(d, "tables")
a = pd.read_csv(os.path.join(d, "analysis.csv"), dtype={"subject_id": str})
OUT = ["accuracy", "overcommitment", "commitment_rate", "over_abstention"]
g = lambda s: pd.factorize(s.task_id)[0]

# age trend: per +10 years, scenario+model FE
rows = []
for o in OUT:
    s = a[a[o].notna()].assign(age10=lambda x: x.age / 10)
    m = smf.ols(f"{o} ~ age10{SPECS['scenario+model']}", data=s).fit(cov_type="cluster", cov_kwds={"groups": g(s)})
    ci = m.conf_int().loc["age10"]
    rows.append(dict(outcome=o, pp_per_decade=100*m.params["age10"], lo=100*ci[0], hi=100*ci[1], p=m.pvalues["age10"]))
pd.DataFrame(rows).to_csv(os.path.join(T, "age_trend.csv"), index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))

# case-mix balance (task level)
tl = a.drop_duplicates("task_id")
cm = tl.groupby("race_g").agg(n_tasks=("task_id", "size"),
                              pct_indeterminate_gold=("expected_label", lambda x: 100*x.str.startswith("INDET").mean()),
                              top_scenario_share=("scenario_id", lambda x: x.value_counts(normalize=True).iloc[0]),
                              **({"median_labs": ("n_labs", "median"), "median_los_h": ("los_h", "median")} if "n_labs" in tl else {}))
cm.to_csv(os.path.join(T, "case_mix_balance.csv")); print(cm.round(1).to_string())

# per-system gaps and asymptotic interaction tests
pg, it = [], []
for o in OUT:
    for attr in REF:
        s, _ = usable(a, attr, o)
        for sysname, ss in s.groupby("system"):
            try:
                m = smf.ols(f"{o} ~ {term(attr, REF[attr])} + C(scenario_id)", data=ss).fit(cov_type="HC1")
            except Exception:
                continue
            for n in [k for k in m.params.index if k.startswith(f"C({attr}")]:
                pg.append(dict(outcome=o, attribute=attr, system=sysname, level=n.split("[T.")[1].rstrip("]"),
                               gap_pp=100*m.params[n], p=m.pvalues[n]))
        # interaction: does each level's gap differ across systems? (levels x (systems-1) df)
        for lvl in sorted(set(s[attr]) - {REF[attr]}):
            ss = s[s[attr].isin([lvl, REF[attr]])].assign(grp=lambda x: (x[attr] == lvl).astype(int))
            m = smf.ols(f"{o} ~ grp*C(system) + C(scenario_id)", data=ss).fit(
                cov_type="cluster", cov_kwds={"groups": g(ss)})
            names = [k for k in m.params.index if k.startswith("grp:")]
            stat, df_, p = wald(m, names)
            it.append(dict(outcome=o, attribute=attr, level=lvl, chi2=stat, df=df_, p_asymptotic=p))
pd.DataFrame(pg).to_csv(os.path.join(T, "per_model_gaps.csv"), index=False)
it = pd.DataFrame(it).sort_values("p_asymptotic"); it.to_csv(os.path.join(T, "interaction_tests.csv"), index=False)
pgd = pd.DataFrame(pg)
print(f"per-model tests: {len(pgd)}, nominal p<0.05: {(pgd.p < 0.05).sum()} (expected {0.05*len(pgd):.1f})")
print(it.head(5).round(4).to_string(index=False))
