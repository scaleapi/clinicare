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

Everything here is MIMIC-derived, and `demographics.csv` holds subject and admission ids. Keep the
data directory outside the repo: `DATA` below is an absolute path of your choosing.

| File | What it is |
| :-- | :-- |
| `$DATA/tasks.csv` | the original cohort bundle's `full750.csv` ([DATA_ACCESS.md](../../DATA_ACCESS.md)) |
| `$DATA/verdicts.csv` | one row per case per system (12,000 rows for the paper). Either `task_id,system,verdict`, or the table `benchmark/eval/report/extract_job_runs.py` writes for the sixteen leaderboard job dirs |
| `$MIMIC_HOSP` | the MIMIC-IV `hosp` directory: `patients.csv.gz`, `admissions.csv.gz` and, for the optional chart-volume step, `labevents.csv.gz` |

The scripts need pandas, scipy and statsmodels, which the benchmark itself does not.

## Run

```bash
cd paper/subgroup_analysis
export MIMIC_HOSP=/path/to/mimiciv/hosp
DATA=/path/outside/the/repo/subgroup_data    # holds tasks.csv and verdicts.csv
W() { uv run --with pandas --with scipy --with statsmodels python "$@"; }
W pull_demo.py "$DATA"          # demographics.csv
W pull_density.py "$DATA"       # record_density.csv (optional; scans labevents, about 10 min)
W prep.py "$DATA"               # analysis.csv
W subgroup_analysis.py "$DATA"  # the 20 omnibus tests, effects and detectable differences
W extras.py "$DATA"             # age trend, case mix, per-system gaps, interaction tests
W perm.py "$DATA" 300 8        # permutations, number of interactions re-tested
W focus.py "$DATA" 1000         # the missing-race follow-up; permutations
```

Tables go to `$DATA/tables/`. The scripts print the figures the text quotes.

## What each step does

| Script | Does |
| :-- | :-- |
| `pull_demo.py` | Joins each case to MIMIC `patients` and `admissions`. Admission fields (race, insurance, language, marital status) come from the index admission. The two patient-level scenarios (`renal-trajectory`, `frequent-admitter`) take the patient's most common value, within the case window when there is one, except marital status, which is read from the index admission only and so is empty for these 60 cases. Cases scoped to a note get their patient from the admission. Age is `anchor_age + year(admittime) - anchor_year`, at the index admission, or at the patient's last admission for the patient-level scenarios. |
| `pull_density.py` | Chart volume per case: lab rows and length of stay, for the index admission. The patient-level scenarios take the admissions that overlap the case window, or all of the patient's admissions when there is no window. Optional: it adds a chart-volume row to `focus.py` and to the case mix in `extras.py`. The paper quotes no chart-volume figure, and this step was not run against MIMIC for the reconstruction. |
| `prep.py` | Collapses the 27 raw race strings to six groups, and builds the insurance, language and age groups and the four outcomes. Overcommitment is defined only on cases whose reference label is Indeterminate and over-abstention only on cases whose reference label is definitive. A run with no verdict counts as incorrect. |
| `stats_core.py` | A linear probability model (risk difference in points) and a logit (odds ratio, joint Wald test), both with standard errors clustered on the case, since every case is answered by all sixteen systems. Three specifications: unadjusted, scenario and system fixed effects, and adding reference-label fixed effects. Minimum detectable difference is 2.80 × the standard error (80% power, two-sided 0.05). Also an interval for a raw rate, clustered on the case, and the Holm correction. |
| `subgroup_analysis.py` | The 20 omnibus tests (4 outcomes × 5 attributes), Holm-corrected, under scenario and system fixed effects. Levels with fewer than 10 cases are dropped. Re-clusters on the patient as a sensitivity check. |
| `extras.py` | Age per decade, case mix by race group, per-system gaps, and the asymptotic subgroup × system interaction tests. |
| `perm.py` | Re-tests the interactions by shuffling the subgroup label across cases within each scenario. |
| `focus.py` | The missing-race result: commitment when the race field is unknown, unable to obtain or declined, against White. A ladder of controls, a sign test across systems, a split by raw value, a permutation P value, and the accuracy side. |

## Checked against the paper

Run on the sixteen leaderboard systems' 12,000 verdicts and the original reference labels, as the
published section was.

**Reproduces exactly**

- Coverage: 750 of 750 for race, sex and age, 745 for insurance, 746 for language.
- None of the 20 omnibus tests survives the Holm correction. Commitment rate × race has the
  smallest raw value, P = 0.029 (Holm 0.58).
- Accuracy per +10 years of age: −0.12 points (95% CI −1.42 to +1.18).
- Supplementary Table "Minimum detectable difference": every case count and every value, except
  Asian vs White accuracy, which is 23.5 points here and was 23.6 in the submitted table.
- The missing-race result: 53 cases; Indeterminate (lack of data) on 22.4% of verdicts against
  14.4%; a commitment gap of −11.5 points with scenario and system fixed effects and −7.8 adding
  reference-label fixed effects; negative for all 16 systems (sign test P = 3.1 × 10⁻⁵); marital
  status missing for 66% of these cases against 9.9% of the others; −6.2 points (P = 0.169) once
  that missingness is controlled; Indeterminate reference labels 24.5% against 18.2%.
  Most of the 9.9% is the coding and not the record: the 60 patient-level cases have no index
  admission, so their marital status is empty by construction, and 59 of them are among the
  others. On the 690 admission-level cases alone, marital status is missing for 65.4% of the
  missing-race cases (34 of 52) against 1.6% of the others (10 of 638), and the controlled gap
  is −6.7 points (P = 0.146).
- The accuracy gap for missing race with reference-label fixed effects, −3.3 points (P = 0.45).
  This is the Unknown vs White row of `subgroup_effects.csv`, from the model with all six race
  groups. `focus.py` also prints a fit on the Unknown and White cases alone, −3.0 (P = 0.50).
- No subgroup × system interaction survives the permutation test. The eight largest of the 48
  screened were re-tested with 300 permutations, the command above; corrected over all 48, the
  smallest Holm-corrected P is 0.95. At 300 permutations a corrected P cannot fall below
  48/301 = 0.16, so that run could not have rejected whatever the data. Repeated with 1,000
  (`perm.py "$DATA" 1000 8`, where the floor is 48/1001 = 0.048), the smallest corrected P is
  0.48 and none survives. The null medians are 16 to 48 at 300 permutations, as the revised
  Supplementary Information quotes, and 15 to 50 at 1,000.

Two of these depend on choices the first version of this reconstruction got wrong and that were
then found by matching the published numbers: age for the patient-level scenarios is taken at
the patient's last admission, and marital status is read from the index admission only. With the
first admission in the case window and the patient's most common marital status instead, the age
trend is −0.07 (−1.38 to +1.23), marital status is missing for 1.6% of the other cases, and the
controlled gap is −4.9 points (P = 0.30).

**Does not reproduce**

| | Submitted | Here |
| :-- | :-- | :-- |
| Overcommitment × age omnibus test | P = 0.032 (Holm 0.62) | P = 0.22 |
| Permutation null median of the interaction statistic (15 df) | 41 | 16 to 48 across the eight interactions re-tested |

Sixteen other sets of age bands were tried for the first; none gives 0.032. The revised
Supplementary Information reports what these scripts give: after commitment rate × race, the
smallest raw values are accuracy × race (P = 0.055) and commitment rate × age (P = 0.058), both
Holm 1.00. Neither difference changes a conclusion of the section.

**On the corrected reference labels**

Replacing `expected_label` in `tasks.csv` with the corrected cohort's labels (25 of 750 differ):
none of the 20 omnibus tests survives the Holm correction (smallest Holm-corrected P = 0.58,
commitment rate × race, which does not depend on the labels), and the missing-race commitment
gap is −11.5 points, −6.2 adding reference-label fixed effects and −4.0 (P = 0.36) once missing
marital status is controlled.

**Choices the published section does not state, so they are assumptions here**

- the age bands (under 50, 50 to 64, 65 to 79, 80 and over) and the age reference group
  (50 to 64). The overcommitment × age test above is the result most likely to depend on this;
- the reference groups: White, Male, Private insurance, English;
- that the 20 omnibus tests use the scenario and system specification;
- how race strings outside the five named groups are collapsed into "Other".
