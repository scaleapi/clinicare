"""Step 6. Arbitrate the interaction tests by within-scenario permutation: shuffle the subgroup label
across tasks but only within a scenario (keeps case mix and the within-task correlation), refit, and
compare the observed chi2 to the permutation null. The asymptotic chi2 over-rejects at this cluster count."""
import sys, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from stats_core import REF, usable, wald, holm
d = sys.argv[1]; T = os.path.join(d, "tables"); B = int(sys.argv[2]) if len(sys.argv) > 2 else 300; TOP = int(sys.argv[3]) if len(sys.argv) > 3 else 30
a = pd.read_csv(os.path.join(d, "analysis.csv"), dtype={"subject_id": str})
full = pd.read_csv(os.path.join(T, "interaction_tests.csv"))            # every interaction screened
it = full.head(TOP)                                                      # the largest, re-tested here
rng = np.random.default_rng(0)

def chi2(ss):
    m = smf.ols(f"{o} ~ grp*C(system) + C(scenario_id)", data=ss).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(ss.task_id)[0]})
    return wald(m, [k for k in m.params.index if k.startswith("grp:")])[0]

res = []
for _, r in it.iterrows():
    o, attr, lvl = r.outcome, r.attribute, r.level
    s, _ = usable(a, attr, o)
    ss = s[s[attr].isin([lvl, REF[attr]])].copy()
    tasks = ss.drop_duplicates("task_id")[["task_id", "scenario_id", attr]]
    obs = chi2(ss.assign(grp=(ss[attr] == lvl).astype(int)))
    null = []
    for _ in range(B):
        perm = tasks.copy()
        perm[attr] = perm.groupby("scenario_id")[attr].transform(lambda x: rng.permutation(x.values))
        lab = perm.set_index("task_id")[attr]
        null.append(chi2(ss.assign(grp=(ss.task_id.map(lab) == lvl).astype(int))))
    null = np.array(null)
    res.append(dict(outcome=o, attribute=attr, level=lvl, chi2=obs, df=r.df, p_asymptotic=r.p_asymptotic,
                    null_median=np.median(null), p_perm=(1 + (null >= obs).sum()) / (B + 1)))
res = pd.DataFrame(res)
# Holm over every interaction screened, not only those re-tested: they were chosen as the largest
# of that family, so the ones not re-tested enter the correction with p = 1.
p_all = np.ones(len(full)); p_all[:len(res)] = res.p_perm
res["p_perm_holm"] = holm(p_all)[:len(res)]
res.to_csv(os.path.join(T, "interaction_permutation.csv"), index=False)
print(res.round(4).to_string(index=False))
