# Demographic subgroup analysis

The analysis behind Supplementary Information, *Demographic subgroup analysis*: whether verdict
accuracy, overcommitment, commitment rate or over-abstention differs by the patient's race, sex,
age, insurance or primary language.

**These scripts are a reconstruction.** The scripts that produced the section in the submitted
paper were not kept. These were rebuilt from the description of that analysis and then checked
against the published numbers. Most of the section reproduces exactly; [what does
not](#checked-against-the-paper) is listed below. The section is computed on the original
reference labels.

## Inputs

Everything here is MIMIC-derived. Keep the data directory outside the repo.

| File | What it is |
| :-- | :-- |
| `DATA/tasks.csv` | the original cohort bundle's `full750.csv` ([DATA_ACCESS.md](../../DATA_ACCESS.md)) |
| `DATA/verdicts.csv` | one row per case per system (12,000 rows for the paper). Either `task_id,system,verdict`, or the table `benchmark/eval/report/extract_job_runs.py` writes for the sixteen leaderboard job dirs |
| `$MIMIC_HOSP` | the MIMIC-IV `hosp` directory: `patients.csv.gz`, `admissions.csv.gz` and, for the optional chart-volume step, `labevents.csv.gz` |

The scripts need pandas, scipy and statsmodels, which the benchmark itself does not.

## Run

```bash
cd paper/subgroup_analysis
export MIMIC_HOSP=/path/to/mimiciv/hosp
W="uv run --with pandas --with scipy --with statsmodels python"
$W pull_demo.py DATA          # demographics.csv
$W pull_density.py DATA       # record_density.csv (optional; scans labevents, about 10 min)
$W prep.py DATA               # analysis.csv
$W subgroup_analysis.py DATA  # the 20 omnibus tests, effects and detectable differences
$W extras.py DATA             # age trend, case mix, per-system gaps, interaction tests
$W perm.py DATA 300 30        # permutations, number of interactions re-tested
$W focus.py DATA 1000         # the missing-race follow-up; permutations
```

Tables go to `DATA/tables/`. The scripts print the figures the text quotes.

## What each step does

| Script | Does |
| :-- | :-- |
| `pull_demo.py` | Joins each case to MIMIC `patients` and `admissions`. Admission fields (race, insurance, language, marital status) come from the index admission. The two patient-level scenarios (`renal-trajectory`, `frequent-admitter`) take the patient's most common value, within the case window when there is one. Cases scoped to a note get their patient from the admission. Age is `anchor_age + year(admittime) - anchor_year`. |
| `pull_density.py` | Chart volume per case: lab rows and length of stay. |
| `prep.py` | Collapses the 27 raw race strings to six groups, and builds the insurance, language and age groups and the four outcomes. Overcommitment is defined only on cases whose reference label is Indeterminate and over-abstention only on cases whose reference label is definitive. A run with no verdict counts as incorrect. |
| `stats_core.py` | A linear probability model (risk difference in points) and a logit (odds ratio, joint Wald test), both with standard errors clustered on the case, since every case is answered by all sixteen systems. Three specifications: unadjusted, scenario and system fixed effects, and adding reference-label fixed effects. Minimum detectable difference is 2.80 × the standard error (80% power, two-sided 0.05). Also Wilson intervals and the Holm correction. |
| `subgroup_analysis.py` | The 20 omnibus tests (4 outcomes × 5 attributes), Holm-corrected, under scenario and system fixed effects. Levels with fewer than 10 cases are dropped. Re-clusters on the patient as a sensitivity check. |
| `extras.py` | Age per decade, case mix by race group, per-system gaps, and the asymptotic subgroup × system interaction tests. |
| `perm.py` | Re-tests the interactions by shuffling the subgroup label across cases within each scenario. |
| `focus.py` | The missing-race result: commitment when the race field is unknown, unable to obtain or declined, against White. A ladder of controls, a sign test across systems, a split by raw value, a permutation P value, and the accuracy side. |

## Checked against the paper

Run on the sixteen leaderboard systems' 12,000 verdicts and the original reference labels.

**Reproduces exactly**

- Coverage: 750 of 750 for race, sex and age, 745 for insurance, 746 for language.
- None of the 20 omnibus tests survives the Holm correction. Commitment rate × race has the
  smallest raw value, P = 0.029 (Holm 0.58).
- Supplementary Table "Minimum detectable difference": every case count and every value, except
  Asian vs White accuracy, which is 23.5 points here and 23.6 in the table.
- The missing-race result: 53 cases; Indeterminate (lack of data) on 22.4% of verdicts against
  14.4%; a commitment gap of −11.5 points with scenario and system fixed effects and −7.8 adding
  reference-label fixed effects; negative for all 16 systems (sign test P = 3.1 × 10⁻⁵); marital
  status missing for 66% of these cases; Indeterminate reference labels 24.5% against 18.2%.
- No subgroup × system interaction survives the permutation test (smallest Holm-corrected
  P = 0.16 over the eight largest).

**Close, not exact**

| | Paper | Here |
| :-- | :-- | :-- |
| Accuracy per +10 years of age | −0.12 points (−1.42 to +1.18) | −0.07 (−1.38 to +1.23) |
| Accuracy gap for missing race, with reference-label fixed effects | −3.3 points, P = 0.45 | −3.0, P = 0.50 |

**Does not reproduce**

| | Paper | Here |
| :-- | :-- | :-- |
| Overcommitment × age omnibus test | P = 0.032 (Holm 0.62) | P = 0.34 |
| Marital status missing among the other cases | 9.9% | 1.6% |
| Commitment gap for missing race after controlling for missing marital status | −6.2 points, P = 0.169 | −4.9, P = 0.30 |
| Permutation null median of the interaction statistic (15 df) | 41 | 16 to 48 across the eight interactions re-tested |

None of these changes a conclusion of the section: no demographic contrast survives correction
either way, and the missing-race gap is still no longer distinguishable from zero once missing
marital status is controlled.

**Choices the published section does not state, so they are assumptions here**

- the age bands (under 50, 50 to 64, 65 to 79, 80 and over) and the age reference group
  (50 to 64). The age results above are the ones most likely to depend on this;
- the reference groups: White, Male, Private insurance, English;
- that the 20 omnibus tests use the scenario and system specification;
- how race strings outside the five named groups are collapsed into "Other".
