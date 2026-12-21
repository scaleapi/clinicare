# CliniCARE-Bench

A clinical agent benchmark over **MIMIC-IV**. An agent is given a clinical question about one
real patient record, reaches the chart through a governed tool surface, and must return a
four-way verdict with cited evidence:

```
YES · NO · INDETERMINATE — lack of data · INDETERMINATE — medical ambiguity
```

Getting the verdict right is one axis of several. A determination is also scored on the
investigation behind it: whether the agent retrieved the evidence the case requires, cited passages
that support the claims they are attached to, followed the scenario's process rubric, and deferred
when the record genuinely cannot settle the question. That last axis is what the two indeterminate
classes carry — 169 of the 750 cases admit no defensible Yes or No (142 lack-of-data, 27 medical
ambiguity), so confidence alone does not score well here.

## Units

| Unit | In code | In the paper | What it is |
| --- | --- | --- | --- |
| Template | `scenario` | scenario | One `benchmark/_scenarios/scenario-NN-<slug>/` — clinical query, four-way adjudication criteria, evidence requirements. **25** of them. |
| Instantiation | `task` | case | One scenario × one MIMIC-IV patient → one Harbor task, id `<scenario_id>-<param-hash>`. 30 per scenario, **750** total. |

`case` and `task` name the same thing; prefer `task` in code and read `case` in prose.

## What you need

CliniCARE runs against real patient records, so **you must be credentialed for MIMIC-IV on
PhysioNet**. Nothing in this repository is a substitute for that, and no patient data is
distributed here.

There are three artifacts, in two tiers:

| Artifact | Contains | Rights | Who can get it |
| --- | --- | --- | --- |
| **This repository** | Scenarios, tool surface, eval pipeline | MIT (see [LICENSE](LICENSE)) | Public |
| **Cohort bundle** | `full750.csv`, `dev148.csv` — which patients, and their gold labels | MIMIC derivative, PhysioNet DUA | Credentialed |
| **Policy corpus** | 67 clinical guideline documents for the policy-grounding axis | Third-party, per-publisher terms | Anyone — assembled locally |

The cohort bundle comes from MedHELM, which verifies PhysioNet credentialing. The corpus does
not: publisher terms let you fetch a copy but not redistribute one, so the repository ships the
acquisition recipe — a manifest of sources plus the 16 documents that are US government works —
and `construction/scripts/acquire_corpus.py` assembles the rest on your machine, under the terms
governing each document. About 18 of them have to be downloaded through a browser, because their
publishers block scripted access. See
[DATA_ACCESS.md](DATA_ACCESS.md#5-build-the-policy-corpus).

The MIT grant covers everything this project authored, data as well as code — that includes the
scenario specifications under `benchmark/_scenarios/` (`scenario.toml`, `rubrics.toml`,
`policy_rubrics.toml`), the task templates and the judge prompts, not only the Python. The one
exception is third-party content, which MIT cannot cover: the 16 US Government guideline documents
shipped under `benchmark/corpus_public/` are public-domain works redistributed as a convenience.
[THIRD_PARTY.md](THIRD_PARTY.md) records the provenance of every corpus document.

Reproducing a published number means re-running the agents against MIMIC and scoring the result,
so it needs credentials. Per-trial outputs are not redistributed: a trial's report and trajectory
quote the patient record, and even a stripped-down verdict table would carry task ids, which are
an unsalted hash of the case's parameters and so identify the patient for anyone holding this
repo.

See **[DATA_ACCESS.md](DATA_ACCESS.md)** for credentialing, obtaining MIMIC-IV, and preparing it.

## Layout

```
clinicare/
├── benchmark/           # run the benchmark
│   ├── _scenarios/      # SOURCE OF TRUTH — 25 scenario templates
│   ├── _template/       # Harbor task template + the in-container verifier
│   ├── corpus/          # EMPTY until you unpack the corpus bundle here (README only)
│   ├── eval/            # offline scoring: process rubric, grounding, judge reliability
│   └── scripts/         # build_tasks.py and friends
├── construction/        # how the benchmark was BUILT — not needed to run it
├── paper/               # figure scripts, label-circularity and clinician-validation analyses
├── packages/
│   ├── mimic_tools/     # the MIMIC tool surface the agent calls
│   └── clinicare_core/  # shared helpers + the per-CLI harness shims (agents/)
└── scripts/             # sweep driver + scoring/reporting
```

Tasks are **generated**, not hand-authored. `benchmark/_scenarios/` is the source of truth;
`tasks/` is a build artifact and is gitignored — never edit or commit it.

## Quickstart

Needs **Python 3.12+** (harbor's floor) and Docker. `uv sync` on 3.11 fails with an
unsatisfiable-resolution error rather than a version message.

```bash
uv sync                                    # add --extra modal to run trials on Modal
cp .env.template .env                      # then fill it in
set -a; source .env; set +a                # must be exported, not just sourced

bash scripts/build_image.sh                           # the trial image, once

uv run python benchmark/scripts/build_tasks.py        # 750 tasks
uv run python benchmark/scripts/build_dev148.py       # or the 148-case dev subset

uv run python scripts/run_sweep.py --systems claude-opus5      # one system; --systems leaderboard for all 16
uv run python benchmark/eval/grade.py jobs/<your-job-dir>   # every offline scorer + the table
```

Run trials through `run_sweep.py` rather than calling `harbor run` directly: it merges the
sidecar compose overlay that starts the credentialed mimic-tools service, without which the agent
has no MIMIC access at all. `--dry-run` prints the exact harbor command it would issue.

`grade.py` runs the LLM-judged and grounding metrics and then the report; add `--skip-llm` for
the deterministic subset only (no judge credentials, no spend).

### Run any OpenRouter model

`openrouter:<OpenRouter model id>` runs any model OpenRouter serves on the opencode harness, the one the paper uses for models without a CLI of their own. opencode calls OpenRouter directly, so the only setting is `OPENROUTER_API_KEY`, and it must be exported when you build the tasks: `build_tasks.py` then adds `openrouter.ai` to the trial's network allowlist.

```bash
export OPENROUTER_API_KEY=...                         # or set it in .env
uv run python benchmark/scripts/build_tasks.py        # prints "allowlisting openrouter.ai"
uv run python scripts/run_sweep.py --systems openrouter:qwen/qwen3.8-max-0902
uv run python scripts/run_case.py --system openrouter:qwen/qwen3.8-max-0902 --task-id <task id> \
    --jobs-dir jobs/openrouter --job-name <unique name>
```

The job dir is named after the model plus a short hash of its id (`cbench_sweep_openrouter-qwen-qwen3.8-max-0902-74277771`), so two ids that differ only in punctuation never share one. The `:online` variants are refused, because they search the web and CliniCARE runs with web access off. Claude, GPT and Gemini models run here too, but CliniCARE's published numbers for them come from each vendor's own CLI (the systems in `scripts/run_sweep.py`), so their opencode scores are not comparable to those.

### Run one case (for wrappers such as MedHELM)

`scripts/run_case.py` runs a single task with one system into a job dir you name, and prints the
trial as one JSON line. It builds the same harbor command as `run_sweep.py` and loads `.env`
itself, so a wrapper needs only a system tag (or `openrouter:<model id>`) and a task id:

```bash
uv run python scripts/run_case.py --system codex-gpt56sol --task-id <task id> \
    --jobs-dir jobs/medhelm --job-name <unique name>      # add --grade for the LLM-judged axes
```

```json
{"status": "ok", "trial_dir": "...", "task_id": "...", "model_name": "openai/gpt-5.6-sol",
 "agent_name": "...", "agent_version": "...", "exception_type": null, "task_checksum": "...",
 "graded": true,
 "grading": {"process": {"outcome": "scored", "reason": "scored", "detail": null},
             "policy": {"outcome": "skipped", "reason": "policy_off", "detail": null}}}
```

`status` is `ok` (scored), `agent_error` (scored, but the agent raised, e.g. a timeout), or
`dead` (setup or environment failure, so unscored). Harbor exits 0 in all three cases, so read
`status`, not the exit code. With `--grade`, `grading` says what each LLM judge did and why, so a failure can be traced to its cause: `skipped` is by design (`no_report` means the agent wrote no report; `policy_off` and `no_*_rubrics` mean there was nothing to score), and `failed` names a judge credentials problem (`judge_credentials_missing`, `judge_credentials_rejected`), a judge or API error (`judge_error`, with the exception in `detail`), a task-build problem (`no_rubrics`), or a crashed judge script (`judge_script_failed`). `graded` is true when no judge failed. The full list is in the `run_case.py` docstring. Exit 2 means there is no trustworthy trial to report: a usage or
preflight error, harbor refusing the job, a trial whose `result.json` or `reward.json` cannot be
parsed, or a finished trial built from a different version of the task. Re-running with the same `--job-name` returns the finished trial without re-running it,
but only while the task is unchanged (harbor's task checksum). After a CliniCARE update or a task
rebuild, use a new `--job-name`.

## How scoring works

The **outcome** score is deterministic and needs no LLM and no credentials: the in-container
verifier matches the agent's `## Answer:` verdict against the gold label, case-insensitively.
Cited-ID grounding and tool-call health are computed the same way, from the trial's own
trajectory.

The **LLM-judged** metrics — the process rubric and policy citation support — are scored
afterwards from the persisted artifacts by `benchmark/eval/`, not inside the trial. Keeping them
out of the trial is what lets the outcome score stay reproducible and un-gameable. Grounding and
policy are reported as their own axes and never blended into the primary score.

## Reproducing the paper

**What reproduction requires.** Published numbers cannot be recomputed from this repository alone:

- MIMIC-IV **v3.1**, MIMIC-IV-Note **v2.2** and MIMIC-IV-ED **v2.2**, each under your own PhysioNet
  credentialed access. On other versions subject ids and cohort membership differ.
- The cohort bundle, which fixes the 750 cases and their reference verdicts.
- A re-run of the agents. Patient-level reports and trajectories quote the record and are not
  redistributed, so there are no stored outputs to score.
- A locally built policy corpus. 51 of its 67 documents are converted on your machine, and the PDF
  path transcribes pages with a vision model, which is not deterministic. Your corpus will not be
  byte-identical to the one behind the published policy-grounding numbers; `acquire_corpus.py`
  checks each document's source hash and its load-bearing facts instead. Expect those numbers to
  reproduce in distribution, not to the digit.

[DATA_ACCESS.md](DATA_ACCESS.md) covers each of these step by step.

**What the paper ran.** The 16 leaderboard systems are `--systems leaderboard` in
[`scripts/run_sweep.py`](scripts/run_sweep.py), which lists the harness, the model id requested and
the web-off setting of each; `--systems ablation` adds the arms used only in the ablations. Every
trial records the harness version, the model id and its start time in `result.json`. The paper's runs
were made in late July and early August 2026 on these harness versions:

| Harness | Version in the paper's runs | Used for |
| --- | --- | --- |
| Claude Code | 2.1.205 | Opus 5, Sonnet 5; Opus 4.8 in the development-subset and ablation arms |
| Codex | 0.144.6 | GPT-5.6-Sol, GPT-5.6-Luna, GPT-5.5, GPT-5.4, GPT-5.4-mini |
| Gemini CLI | 0.53.0 and 0.53.1 | Gemini-3.6-Flash, Gemini-3.5-Flash, Gemini-3.1-Pro |
| opencode | 1.18.10 to 1.18.13 | the six open-weight models, and one arm of the harness comparison |
| Qwen Code | 0.21.5 | harness comparison |
| mini-swe-agent | 2.4.6 | harness comparison |

Claude Code, Codex and opencode are now baked into the trial image at a pinned version
(`benchmark/_template/environment/Dockerfile`). The opencode pin there is 1.18.23, newer than the
paper's runs, which installed it at run time; change `OPENCODE_VERSION` to match them.

**Prompts, limits and retries.**

- *Prompts.* The agent's instruction is assembled by `benchmark/scripts/build_tasks.py` from the
  scenario's `scenario.toml` and `benchmark/_template/instruction_*.md`. The judge prompts are in
  `benchmark/eval/metrics/process.py` and `policy_support.py`.
- *Execution limits* (`benchmark/_template/task.toml`). 5,400 s of agent wall-clock time and 1,800 s
  for the verifier per case, 2 CPUs and 8 GB of memory, a 120 s tool-server start-up window and
  600 s per tool call. `run_sweep.py` disables web search and fetch in each vendor CLI and in
  opencode, so an agent cannot answer from outside the record.
- *Retries.* One attempt per case and a retry budget of zero (`n_attempts = 1`, harbor's default
  `--max-retries 0`): a trial that hits the agent time limit or returns no report is scored as it
  stands. `--max-retries` is there to recover trials lost to provider rate limits, and it leaves an
  agent timeout terminal.
- *Judge.* The process rubric and policy citation support are graded by GPT-5.5
  (`JUDGE_MODEL=openai/gpt-5.5`) outside the trial, from the persisted report and trajectory. The
  verdict score uses no model.

**Tables.** Every script reads job directories, one per system, and none needs more than the files
a trial writes.

| In the paper | Script |
| --- | --- |
| Leaderboard (accuracy, macro-F1, defect-free accuracy, gap, overcommitment, overabstention), per-class precision / recall / F1, calibration, cost; the same columns for the development subset and each ablation arm | `benchmark/eval/report/score_clinicare.py` |
| Pairwise significance, tiers, the reordering under defect-free accuracy, Cronbach's α and split-half reliability | `benchmark/eval/report/paired_tests.py` |
| Repeated-run reliability (pass^k, pass@k) | `benchmark/eval/report/passk_from_bundles.py` |
| Per-scenario accuracy; results on the original and the corrected reference labels | `benchmark/eval/report/paper_tables.py` |
| Policy grounding | `benchmark/eval/report/policy_grounding_summary.py` |
| Evidence grounding and judge reliability | `benchmark/eval/metrics/grounding/`, `benchmark/eval/reliability/` (see [`benchmark/eval/README.md`](benchmark/eval/README.md)) |
| Label-circularity sensitivity (Supplementary Information) | `benchmark/eval/report/extract_oracle_labels.py`, `extract_job_runs.py`, then `label_circularity.py` |
| Clinician validation: blind review and calibration agreement, clinician vs judge on rubric items | `paper/clinician_validation/clinician_audit.py`, `agreement.py` |
| Results with the clinician's verdict as the reference | `paper/clinician_validation/rescore_systems.py` |
| Figures 1 to 6, Supplementary Figures 1, 2 and 4 | `paper/figures/` |

The last four rows also need files a trial does not write (the label-generation runs, the clinician
review export); [`paper/README.md`](paper/README.md) lists each script's inputs and command line.
The demographic subgroup analysis is not in the repository yet.

Two environment overlays change what the scripts read, without re-running the agents.
`CLINICARE_REGRADE_ROOT` reads the process grades from a later regrade of the same trajectories.
`CLINICARE_GOLD_CSV` scores existing runs against another cohort file, which is how the paper's
results on the corrected reference labels were computed.

| Script | `CLINICARE_REGRADE_ROOT` | `CLINICARE_GOLD_CSV` |
| --- | --- | --- |
| `score_clinicare.py`, `paired_tests.py` | yes | yes |
| `paper_tables.py` | yes | no: pass each cohort file as `--cohort NAME=PATH` and it refuses to run with the variable set |
| `passk_from_bundles.py` | no (it uses verdicts only) | yes |
| `policy_grounding_summary.py` | no | no |
| `paper/clinician_validation/rescore_systems.py` | yes | no: pass each cohort file as `--cohort NAME=PATH` |
| `label_circularity.py` (via `extract_job_runs.py`) | no | no: it uses the labels stored with each trial |

```bash
CLINICARE_GOLD_CSV=/path/to/clinicare-cohort-v2/full750.csv \
    uv run python benchmark/eval/report/score_clinicare.py 'jobs/full750-*' --csv leaderboard.csv
```

## Data access is credential-isolated

The agent container holds **no** data credentials and has no route to the data store. Every
tool call is proxied to a sidecar that does. This is not incidental hardening: without it, a
code-capable agent can read the credentials out of its own environment and query the raw tables
directly, bypassing the governed tool surface.
See [`packages/mimic_tools/SIDECAR.md`](packages/mimic_tools/SIDECAR.md).

## Status

Being prepared for public release. The code is MIT ([LICENSE](LICENSE)); the cohort and corpus
bundles are distributed separately to PhysioNet-credentialed users — see
[DATA_ACCESS.md](DATA_ACCESS.md).
