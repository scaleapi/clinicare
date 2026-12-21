"""Model helpers: linear probability model (risk difference, pp) and logit (OR, joint Wald),
both with standard errors clustered on the task. Each task is answered by every system, so the
rows are not independent; clustering is what keeps the 12,000 rows from manufacturing significance."""
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

SPECS = {"unadjusted": "", "scenario+model": " + C(scenario_id) + C(system)",
         "scenario+model+gold": " + C(scenario_id) + C(system) + C(expected_label)"}
REF = {"race_g": "White", "sex": "Male", "age_g": "50-64", "insurance_g": "Private", "language_g": "English"}
Z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)   # 2.80: MDE at 80% power, two-sided 0.05

def usable(df, attr, outcome, min_tasks=10):
    """Rows with a defined outcome, dropping levels with <10 tasks in that outcome's denominator."""
    s = df[df[outcome].notna() & df[attr].notna()]
    n = s.groupby(attr).task_id.nunique()
    keep = n[n >= min_tasks].index
    return s[s[attr].isin(keep)], sorted(set(n.index) - set(keep))

def term(attr, ref):
    return f"C({attr}, Treatment(reference='{ref}'))"

def lpm(s, outcome, attr, spec, cluster="task_id"):
    f = f"{outcome} ~ {term(attr, REF[attr])}{SPECS[spec]}"
    m = smf.ols(f, data=s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s[cluster])[0]})
    names = [k for k in m.params.index if k.startswith(f"C({attr}")]
    return m, names

def wald(m, names):
    """Joint Wald test that all subgroup coefficients are zero (cluster-robust)."""
    if not names: return np.nan, 0, np.nan
    R = np.zeros((len(names), len(m.params)))
    for i, n in enumerate(names): R[i, list(m.params.index).index(n)] = 1
    w = m.wald_test(R, scalar=True)
    return float(w.statistic), len(names), float(w.pvalue)

def logit(s, outcome, attr, spec):
    f = f"{outcome} ~ {term(attr, REF[attr])}{SPECS[spec]}"
    try:
        m = smf.logit(f, data=s).fit(disp=0, maxiter=200, cov_type="cluster",
                                     cov_kwds={"groups": pd.factorize(s["task_id"])[0]})
        return m, [k for k in m.params.index if k.startswith(f"C({attr}")]
    except Exception:
        return None, []

def cluster_ci(y, groups, z=1.96):
    """Mean of y with an interval from the standard error clustered on `groups` (the case)."""
    y = np.asarray(y, float); n = len(y); mu = y.mean()
    tot = pd.Series(y - mu).groupby(np.asarray(groups)).sum()
    g = len(tot)
    if g < 2: return (np.nan, np.nan)
    se = np.sqrt((tot ** 2).sum() * g / (g - 1)) / n
    return mu - z*se, mu + z*se

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj
