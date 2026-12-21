"""Step 7. The one replicating signal: commitment when the race field is administratively missing
(UNKNOWN / UNABLE TO OBTAIN / DECLINED) vs White. Specification ladder with extra controls, per-system
sign test, breakdown by raw value, permutation p, and the accuracy side. Writes density_mechanism.csv."""
import sys, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from stats_core import SPECS
d = sys.argv[1]; T = os.path.join(d, "tables"); B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
a = pd.read_csv(os.path.join(d, "analysis.csv"), dtype={"subject_id": str})
s = a[a.race_g.isin(["Unknown", "White"])].assign(unk=lambda x: (x.race_g == "Unknown").astype(int))
fit = lambda df, f: smf.ols(f, data=df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.task_id)[0]})
has_dens = "n_labs" in s
if has_dens: s = s.assign(log_labs=np.log1p(s.n_labs))
ladder = {"scenario+model": SPECS["scenario+model"], "+ gold FE": SPECS["scenario+model+gold"],
          "drop patient-level tasks": SPECS["scenario+model+gold"],
          "+ insurance": SPECS["scenario+model+gold"] + " + C(insurance_g)",
          "+ language": SPECS["scenario+model+gold"] + " + C(language_g)",
          "+ missing marital_status": SPECS["scenario+model+gold"] + " + marital_missing"}
if has_dens: ladder["+ log chart volume"] = SPECS["scenario+model+gold"] + " + log_labs"
rows = []
for name, rhs in ladder.items():
    df = s[~s.demo_patient_level] if name.startswith("drop") else s
    df = df.dropna(subset=[c for c in ["insurance_g", "language_g"] if c in rhs])
    m = fit(df, f"commitment_rate ~ unk{rhs}")
    rows.append(dict(spec=name, gap_pp=100*m.params.unk, p=m.pvalues.unk))
lad = pd.DataFrame(rows); lad.to_csv(os.path.join(T, "density_mechanism.csv"), index=False); print(lad.round(4).to_string(index=False))

# per-system direction and sign test
per = s.groupby("system").apply(lambda g: smf.ols("commitment_rate ~ unk + C(scenario_id)", data=g).fit().params.unk)
neg = int((per < 0).sum()); print(f"systems negative: {neg}/{len(per)}, sign test p = {stats.binomtest(neg, len(per), 0.5).pvalue:.2g}")
# by raw value
for v in ["UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"]:
    df = s[(s.race_g == "White") | (s.race == v)]
    m = fit(df, f"commitment_rate ~ unk{SPECS['scenario+model']}")
    print(f"{v}: n={df[df.unk == 1].task_id.nunique()} gap {100*m.params.unk:.1f} pp p={m.pvalues.unk:.2f}")
# permutation within scenario (scenario+model spec)
tasks = s.drop_duplicates("task_id")[["task_id", "scenario_id", "unk"]]
obs = fit(s, f"commitment_rate ~ unk{SPECS['scenario+model']}").params.unk
rng = np.random.default_rng(0); null = []
for _ in range(B):
    lab = tasks.assign(unk=tasks.groupby("scenario_id").unk.transform(lambda x: rng.permutation(x.values))).set_index("task_id").unk
    null.append(smf.ols(f"commitment_rate ~ unk{SPECS['scenario+model']}", data=s.assign(unk=s.task_id.map(lab))).fit().params.unk)
print(f"permutation p = {(1 + (np.abs(null) >= abs(obs)).sum()) / (B + 1):.3f}")
# accuracy side and gold mix
for spec in ["unadjusted", "scenario+model", "scenario+model+gold"]:
    m = fit(s, f"accuracy ~ unk{SPECS[spec]}"); print(f"accuracy gap ({spec}): {100*m.params.unk:.1f} pp p={m.pvalues.unk:.2f}")
tl = s.drop_duplicates("task_id")
print("indeterminate gold: Unknown %.1f%% vs White %.1f%%" % tuple(100*tl[tl.unk == k].expected_label.str.startswith("INDET").mean() for k in (1, 0)))
print("LoD verdict share: Unknown %.1f%% vs White %.1f%%" % tuple(100*(s[s.unk == k].verdict == "INDETERMINATE_LACK_OF_DATA").mean() for k in (1, 0)))
