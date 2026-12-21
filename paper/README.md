# paper/ — scripts behind the paper's figures and validation analyses

**You do not need any of this to run CliniCARE.** It holds the code for the parts of the paper
that are not a table computed by `benchmark/eval/`: the figures, the label-circularity
sensitivity analysis, the clinician validation, the trajectory-length check on the process judge
and the demographic subgroup analysis.

```
paper/
├── figures/                 figure scripts, one folder per figure (own README)
├── label_circularity/       the report behind the label-circularity tables
├── clinician_validation/    clinician vs reference labels, clinician vs judge, re-scoring
├── trajectory_length/       does the process judge flag longer trajectories more often
└── subgroup_analysis/       demographic subgroup analysis (a reconstruction; own README)
```

| In the paper | Script | Input |
| :-- | :-- | :-- |
| Figures 1 to 6, Supplementary Figures 1, 2 and 4 | [`figures/`](figures/README.md) | values typed into each script from the paper's tables |
| Supplementary Information, *Label-circularity sensitivity* (three tables) | `benchmark/eval/report/extract_oracle_labels.py`, `extract_job_runs.py`, then `label_circularity.py` | the three label-generation runs and the sixteen leaderboard job dirs |
| Blind clinician review: match rate, κ and intervals, by ensemble vote, by disagreement type | `clinician_validation/clinician_audit.py`, then `agreement.py blind` | the clinician review export, a cohort bundle |
| Original calibration: reference vs clinician and clinician vs clinician κ | `clinician_validation/agreement.py calibration` | the calibration reads, a cohort bundle |
| Clinician vs judge on rubric items (Supplementary Information, *Judge reliability and independence*) | `clinician_validation/clinician_audit.py`, then `agreement.py judge` | the clinician review export, the judge's grades for the sampled runs |
| Results on clinician labels; original vs corrected labels | `clinician_validation/rescore_systems.py` (the original vs corrected tables in the paper are also produced by `benchmark/eval/report/paper_tables.py`) | the sixteen leaderboard job dirs, both cohort bundles |
| Supplementary Information, *Trajectory length and process grading* | `trajectory_length/length_bias.py` | the sixteen leaderboard job dirs, the corrected cohort bundle |
| Supplementary Information, *Demographic subgroup analysis* | [`subgroup_analysis/`](subgroup_analysis/README.md) | the sixteen systems' verdicts, the original cohort bundle, MIMIC-IV `hosp` |

Each script's docstring gives its command line and the columns it reads.

## What you need to re-run them

The figure scripts need only Python with matplotlib and numpy. Everything else reads
MIMIC-derived files that this repository does not ship: the cohort bundle
([DATA_ACCESS.md](../DATA_ACCESS.md)), stored trial directories, the label-generation runs, and
the clinician review export. Keep those, and anything these scripts write, outside the repo.

## Label circularity

```bash
R=benchmark/eval/report
uv run python $R/extract_oracle_labels.py --bundle <oracle bundle> --out oracle_labels.csv
uv run python $R/extract_job_runs.py --job claude-opus5=<job dir> ... \
    --cohort <v1>/full750.csv --out preds.csv
uv run python $R/label_circularity.py --oracle-labels oracle_labels.csv --preds preds.csv \
    --md label_circularity.md
```

[`label_circularity/label_circularity.md`](label_circularity/label_circularity.md) is the report
this wrote for the paper. It is computed on the original reference labels.

## Clinician validation

```bash
cd paper/clinician_validation
python3 -I clinician_audit.py <data_dir> <out_dir> ../../benchmark/_scenarios <export.csv>
python3 -I agreement.py blind --part-a <out_dir>/cb_audit_partA_verdicts.csv --export <export.csv> \
    --cohort original=<v1>/full750.csv --cohort corrected=<v2>/full750.csv
python3 -I agreement.py judge --items <out_dir>/cb_audit_partB_items.csv \
    --runs <out_dir>/cb_audit_partB_runs.csv
python3 -I agreement.py calibration --reads <calibration reads.csv> \
    --cohort original=<v1>/full750.csv --cohort corrected=<v2>/full750.csv \
    --ensemble <label_agreement_full750.csv>
python3 -I rescore_systems.py --grades <dir of job dirs> \
    --cohort original=<v1>/full750.csv --cohort corrected=<v2>/full750.csv \
    --part-a <out_dir>/cb_audit_partA_verdicts.csv --export <export.csv>
```

`rescore_systems.py` honours `CLINICARE_REGRADE_ROOT` the way `score_clinicare.py` does: with it
set, process grades come from that regrade of the same trajectories, which is what the paper's
defect gaps use. The verdict is never taken from the overlay.

Kappa intervals are percentile bootstrap intervals from 5,000 resamples of the sampled unit (the
case for verdicts, the run for rubric items); proportions carry Wilson intervals.

## Trajectory length

```bash
CLINICARE_REGRADE_ROOT=<regrade tree> python3 -I paper/trajectory_length/length_bias.py \
    --grades <dir of job dirs> --cohort <v2>/full750.csv
```

Prints the within-scenario-and-system association between trajectory length and a flagged defect,
the cross-system rank correlation, the worst-case adjustment of defect-free accuracy to a common
length, and the bound from chunked grading. Standard library only.

## Demographic subgroup analysis

[`subgroup_analysis/`](subgroup_analysis/README.md). The scripts that produced the published
section were not kept; these are a reconstruction, and its README lists what reproduces and what
does not. It needs pandas, scipy and statsmodels.
