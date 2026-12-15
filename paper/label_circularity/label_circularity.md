# Label-circularity sensitivity analysis

Reference labels were seeded by a 3-oracle ensemble (`claude-opus-4-8` / `gpt-5.5` / `gemini-3.1-pro-preview`), and 10 of the 16 leaderboard systems come from those same three vendors — two of them running the *identical* model that served as an oracle. So the leaderboard could in principle be rewarding vendor self-agreement rather than clinical capability. This quantifies how much of it does.

**Headline.** On the 73.9% of rows where the ensemble was unanimous, the label does not depend on any single vendor's vote and there is nothing to be circular about; the leaderboard ordering on those rows alone has Spearman rho = 0.973 with the ordering on all rows. On the 24.5% of rows where the ensemble split 2-vs-1 — the rows where one vendor's vote *is* pivotal — the vendor systems' accuracy with their own vendor in the winning pair, minus their accuracy with it dissenting, is +10.4 pp beyond what row difficulty alone explains (permutation p = <0.001).

Deleting all the contested rows moves the 10 vendor systems by +5.3 pp and the 6 systems with no oracle in the ensemble by +5.5 pp, a difference of -0.2 pp. Section 8 states what that licenses.

*The tables and figures in this report are computed from the inputs. The commentary around them in sections 2–8 is fixed text written for the run reported in the paper; on any other input, check it against the tables.*

## 1. How the oracle ensemble voted, and when a single vendor is pivotal

| Oracle vote pattern | Rows | Share | Is any single vendor's vote pivotal? |
|---|---:|---:|---|
| Unanimous (3/3) | 554 | 73.9% | No — drop any one oracle and the remaining two still agree on the same label |
| Split 2-vs-1 | 184 | 24.5% | **Yes** — drop either majority oracle and the label is a 1–1 tie |
| Split 3 ways | 11 | 1.5% | No majority to be pivotal in; resolved by adjudication |
| Fewer than 3 oracle verdicts | 1 | 0.1% | n/a — an oracle produced no report |
| **All gold rows** | **750** | 100% | |

*Cross-reference: the paper reports 556 unanimous / 183 split / 11 three-way. This script recomputes 554/184/11 (plus 1 incomplete) from `jobs/consolidated_oracle_final`, whose `MANIFEST.json` resolves each (row, oracle) by newest-run-wins across four relabel runs. The 2-row difference is unreconciled — most likely a pre-merge trace snapshot — and changes none of the results below. Every figure in this report is computed on the recomputed strata.*

This is the partition the whole analysis rests on: **554 rows (73.9%) carry a label that is reproducible from any 2 of the 3 oracles**, so no vendor could have swung it. The 184 split rows (24.5%) are the entire surface on which circularity can act.

### Is the published gold just the ensemble's majority vote?

Largely yes, and the analysis does not depend on pretending otherwise. Gold departs from the ensemble majority on 1 of the 738 rows that have a majority (0.1%), plus the 11 three-way splits where no majority exists — 12 of 750 rows (1.6%) in total.

Two things are worth separating here. The label pipeline did include boundary reruns, split adjudication and a clinician calibration round, and those *did* move labels — but the consolidated oracle bundle holds the post-rerun traces, so a revision that moved gold also moved the oracle verdicts being compared against it. What this table shows is therefore the narrow claim it can support: **given the final oracle traces, gold is recoverable as their majority vote almost everywhere.** Any vendor-alignment effect found below does transfer to the score; it cannot be waved off on the grounds that gold was set some other way.

## 2. The circularity-free leaderboard

The 554 unanimous rows are a leave-one-vendor-out subset by construction: every label there survives deleting any one oracle. If the published ranking were an artefact of vendor self-agreement, it would move when scored on this subset. Systems with exactly equal accuracy are ranked in listing order, so a tie can show as a one-place change.

| System | Vendor in ensemble | All 750 rows | Rank | Unanimous 554 | Rank | Rank Δ | Split 184 |
|---|---|---:|---:|---:|---:|---:|---:|
| codex-gpt55 | openai **(same model)** | 76.1 | 1 | 82.3 [78.9–85.3] | 1 | 0 | 59.8 |
| claude-opus5 | anthropic | 75.6 | 2 | 79.2 [75.7–82.4] | 3 | -1 | 66.3 |
| claude-sonnet5 | anthropic | 73.9 | 3 | 79.1 [75.5–82.2] | 4 | -1 | 60.3 |
| opencode-glm52 | — | 73.6 | 4 | 78.5 [74.9–81.7] | 5 | -1 | 60.3 |
| codex-gpt56sol | openai | 73.2 | 5 | 79.8 [76.2–82.9] | 2 | +3 | 56.0 |
| gemini-36flash | google | 72.9 | 6 | 77.8 [74.2–81.1] | 7 | -1 | 62.0 |
| gemini-31pro | google **(same model)** | 72.7 | 7 | 78.0 [74.3–81.2] | 6 | +1 | 59.2 |
| gemini-35flash | google | 71.9 | 8 | 76.4 [72.6–79.7] | 9 | -1 | 60.3 |
| codex-gpt54 | openai | 71.1 | 9 | 76.4 [72.6–79.7] | 8 | +1 | 57.1 |
| opencode-ds4flash | — | 70.7 | 10 | 75.1 [71.3–78.5] | 10 | 0 | 58.7 |
| opencode-ds4pro | — | 68.7 | 11 | 74.2 [70.4–77.7] | 11 | 0 | 54.3 |
| codex-gpt56luna | openai | 66.8 | 12 | 72.6 [68.7–76.1] | 13 | -1 | 51.6 |
| opencode-kimik2p7 | — | 66.5 | 13 | 72.7 [68.9–76.3] | 12 | +1 | 50.5 |
| codex-gpt54mini | openai | 66.4 | 14 | 72.2 [68.3–75.8] | 14 | 0 | 50.5 |
| opencode-minimaxm3 | — | 65.9 | 15 | 71.3 [67.4–74.9] | 16 | -1 | 51.1 |
| opencode-qwen37 | — | 65.3 | 16 | 71.7 [67.8–75.3] | 15 | +1 | 48.4 |
| **mean** | | **70.7** | | **76.1** | | | **56.7** |

- All 750 rows vs the circularity-free 554: Spearman rho = 0.973, Kendall tau = 0.899. 4 of 16 systems hold their exact rank, 11 shift by a single place, and the largest move is 3 places
- All 750 rows vs the 184 contested rows: Spearman rho = 0.861, Kendall tau = 0.724
- Separable system pairs (exact McNemar, p<0.05), all rows: 65/120
- Separable system pairs (exact McNemar, p<0.05), circularity-free rows only: 57/120
### Does dropping the contested rows cost the vendors anything?

This is the question the ranking table above is really answering, so it is worth stating as a single number. If the contested rows were inflating the vendor systems, deleting them would have to hurt those systems more than the ones with no oracle in the ensemble.

| Group | Systems | Own vendor dissented on | Accuracy change when contested rows are dropped | Mean rank change |
|---|---:|---:|---:|---:|
| vendor = anthropic | 2 | 51/184 (28%) | +4.4 pp | -1.0 |
| vendor = openai | 5 | 89/184 (48%) | +5.9 pp | +0.6 |
| vendor = google | 3 | 44/184 (24%) | +4.9 pp | -0.3 |
| **all vendor systems** | **10** | | **+5.3 pp** | **+0.0** |
| no oracle in the ensemble | 6 | — | +5.5 pp | +0.0 |
| **difference (vendor − none)** | | | **-0.2 pp** | **+0.0** |

Read the sign carefully. Dropping the contested rows is worth 5.3 pp to the ten vendor systems and 5.5 pp to the disinterested six, so **including** them is worth **+0.2 pp to the vendor systems** — a small advantage, in the circularity direction, not zero. That is the number that reaches the leaderboard, and it is an order of magnitude below the +10.4 pp measured *inside* the contested rows. Section 6 explains why the two differ so much.

The three vendors are not equally exposed, and the per-vendor rows show the mechanism working in the direction it predicts: openai dissented on 48% of contested rows, anthropic dissented on 28% of contested rows, google dissented on 24% of contested rows. The vendor that dissented most often is the one whose systems *gain* most from deleting those rows, and the vendors that were usually in the majority gain least.


Every system loses ground on the contested rows — the mean drop is -19.4 pp — and the six systems with no oracle in the ensemble drop nearly as far as the ten with one (section 6 quantifies the ~1 pp difference). Oracle disagreement marks hard cases, for everybody.

## 3. On the contested rows, does it help to have your vendor in the majority?

Restricted to the 184 rows where the ensemble split 2-vs-1. For each system: accuracy on rows where its own vendor's oracle was in the winning pair, versus rows where its own vendor's oracle was the lone dissenter. Circularity predicts a positive gap.

| The lone dissenter was | Rows | Share of contested |
|---|---:|---:|
| anthropic (`claude-opus-4-8`) | 51 | 27.7% |
| openai (`gpt-5.5`) | 89 | 48.4% |
| google (`gemini-3.1-pro-preview`) | 44 | 23.9% |

| System | Vendor | Own vendor in majority | Own vendor dissented | Gap (pp) | 95% CI | Fisher p | Placebo gap (pp) | DiD (pp) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| gemini-31pro **\*** | google | 64.3 (90/140) | 43.2 (19/44) | **+21.1** | [+4.4, +36.5] | 0.015 | -10.3 | **+31.4** |
| codex-gpt55 **\*** | openai | 70.5 (67/95) | 48.3 (43/89) | **+22.2** | [+8.0, +35.2] | 0.003 | +6.5 | **+15.8** |
| gemini-35flash | google | 61.4 (86/140) | 56.8 (25/44) | **+4.6** | [-11.2, +21.1] | 0.600 | -10.3 | **+14.9** |
| codex-gpt54 | openai | 66.3 (63/95) | 47.2 (42/89) | **+19.1** | [+4.8, +32.4] | 0.011 | +6.5 | **+12.7** |
| codex-gpt56luna | openai | 60.0 (57/95) | 42.7 (38/89) | **+17.3** | [+2.9, +30.8] | 0.027 | +6.5 | **+10.8** |
| claude-sonnet5 | anthropic | 63.2 (84/133) | 52.9 (27/51) | **+10.2** | [-5.3, +25.7] | 0.240 | +1.3 | **+8.9** |
| codex-gpt56sol | openai | 63.2 (60/95) | 48.3 (43/89) | **+14.8** | [+0.5, +28.4] | 0.053 | +6.5 | **+8.4** |
| gemini-36flash | google | 61.4 (86/140) | 63.6 (28/44) | **-2.2** | [-17.3, +14.4] | 0.860 | -10.3 | **+8.1** |
| codex-gpt54mini | openai | 52.6 (50/95) | 48.3 (43/89) | **+4.3** | [-10.0, +18.3] | 0.658 | +6.5 | **-2.1** |
| claude-opus5 | anthropic | 65.4 (87/133) | 68.6 (35/51) | **-3.2** | [-17.1, +12.4] | 0.730 | +1.3 | **-4.5** |

**\*** runs the identical model that served as an oracle, not merely the same vendor.

## 4. Placebo: the same split, for systems with no oracle in the ensemble

These six systems (DeepSeek / Qwen / GLM / MiniMax / Kimi) have no vote in the ensemble, so they cannot gain from circularity. Whatever gap they show is how much harder the rows are where a given vendor dissented — the baseline the gaps above have to clear.

| System | anthropic dissented | openai dissented | google dissented |
|---|---:|---:|---:|
| opencode-ds4flash | +5.2 | -1.7 | -3.5 |
| opencode-ds4pro | +1.9 | +7.3 | -12.2 |
| opencode-glm52 | +4.8 | +1.5 | -7.3 |
| opencode-kimik2p7 | +2.1 | +13.0 | -20.2 |
| opencode-minimaxm3 | +0.1 | +9.7 | -13.5 |
| opencode-qwen37 | -6.3 | +8.8 | -5.1 |
| **placebo mean** | **+1.3** | **+6.5** | **-10.3** |

The placebo is not uniform across vendors, and that matters for reading section 3: rows where openai dissented are genuinely harder for everyone, while rows where google dissented are genuinely *easier*. Subtracting it is what turns a raw gap into an estimate of the vendor-specific part.

## 5. Pooled effect, significance and power

- Raw own-vendor gap, averaged over the 10 vendor systems: **+10.8 pp**
- Placebo gap on the same rows: anthropic +1.3 pp, openai +6.5 pp, google -10.3 pp
- **Difference-in-differences — the vendor-specific effect: +10.4 pp**
- Row-level permutation test, 10,000 reshuffles of which vendor dissented (seed 0): **p = <0.001**, null mean +0.0 pp, null SD +2.4 pp
- Pooled cells across the 10 vendor systems: 730/1161 correct with own vendor in the majority (62.9%) vs 343/679 with own vendor dissenting (50.5%)
- Minimum detectable gap (alpha 0.05, power 0.80): **+20.8 pp per individual system** (n≈116 vs 67). So the per-system rows in section 3 are individually underpowered — only the pooled effect and the permutation test carry weight, and single-system nulls there should not be read as evidence of no effect.

The permutation test is the right one here and a 2×2 test on the pooled cells would not be: all 16 systems answer the same 184 rows, so their errors are correlated and any test treating system×row cells as independent overstates significance. Permuting which vendor dissented, across rows, holds row difficulty and system skill fixed and breaks only the vendor-to-row link.

### Robustness

| Placebo definition | DiD (pp) |
|---|---:|
| mean of the 6 systems with no oracle (headline) | +10.4 |
| median of the same 6 | +9.3 |
| mean of every system not of that vendor | +12.6 |
| no placebo at all (raw gap) | +10.8 |

| Vendor excluded from the average | Systems left | DiD (pp) |
|---|---:|---:|
| anthropic | 8 | +12.5 |
| openai | 5 | +11.8 |
| google | 7 | +7.1 |

The effect keeps its sign and rough size under every variant, so it is not an artefact of the placebo choice or of one vendor. Per-vendor, the raw gaps are anthropic +3.5 pp, openai +15.6 pp, google +7.8 pp — all positive, but far from equal, and the largest belongs to the vendor whose oracle dissented most often (openai, 89 of 184 contested rows).

### The sharpest case: the two systems running an oracle's exact model

| System | Oracle it shares a model with | Own model in majority | Own model dissented | Gap (pp) | 95% CI | Fisher p |
|---|---|---:|---:|---:|---|---:|
| codex-gpt55 | `gpt-5.5` | 67/95 | 43/89 | **+22.2** | [+8.0, +35.2] | 0.003 |
| gemini-31pro | `gemini-3.1-pro-preview` | 90/140 | 19/44 | **+21.1** | [+4.4, +36.5] | 0.015 |

These are the two rows a reviewer will look at first, and they carry the largest raw gaps in the table. That is the expected shape under *either* explanation in section 8: a model is maximally correlated with itself.

## 6. Why a 10 pp effect moves the leaderboard by a fifth of a point

This is the step most likely to be misread, so it is worth separating explicitly. Sections 3–5 and section 2 measure two different things:

- **Spread** compares *two sets of rows within one system*: on contested rows where my vendor won the 2-vs-1, do I score higher than on contested rows where my vendor was the lone dissenter — by more than a disinterested system does? That is the DiD.
- **Level** compares *two sets of systems on the same rows*: do the vendor systems actually end up more accurate than the disinterested ones? That is what a leaderboard reports.

| Contrast | What it compares | Value |
|---|---|---:|
| Spread (raw) | aligned vs misaligned rows, within a system | +10.8 pp |
| Spread (DiD) | the same, net of the placebo | **+10.4 pp** |
| Level, on contested rows | vendor vs disinterested systems (drop from their own unanimous baseline: -19.0 vs -20.0 pp) | +1.0 pp |
| Level, whole benchmark | the same, diluted by the contested share (184/750) | **+0.2 pp** |

The spread is roughly 11x the level effect. A wide spread means a system is better on some rows *and worse on others*, and those average out: a vendor system running +5.2 pp on aligned rows and −5.2 pp on misaligned rows has a 10 pp spread and almost no level advantage.

The averaging is near-complete because a 2-vs-1 split *always* produces one dissenter, so every vendor spends a large share of the contested rows on the losing side. Applying a symmetric ±5.2 pp effect to the observed row counts:

| Vendor | Aligned rows | Misaligned | Net on contested | Net on the whole benchmark |
|---|---:|---:|---:|---:|
| anthropic | 133 | 51 | +2.3 pp | +0.6 pp |
| openai | 95 | 89 | +0.2 pp | +0.0 pp |
| google | 140 | 44 | +2.7 pp | +0.7 pp |

`openai`'s oracle dissented on 89 of 184 contested rows — nearly half — so its systems are penalised almost as often as they are rewarded and net close to nothing. The other two were usually in the majority and net more.

**Two caveats, because this is the reassuring-sounding part.** The dilution is structural: the contested rows are 24.5% of the benchmark and that is a hard ceiling on any effect. The near-cancellation is *not* structural — it depends on the observed dissent rates. Had a vendor been in the majority on, say, 90% of contested rows, the same spread would have been worth roughly 2 pp rather than a fifth of a point. And +0.2 pp is not nothing: it is comparable to several adjacent gaps in the middle of the ranking. It cannot move the top or the bottom, but it is not negligible for mid-table neighbours — bearing in mind that only 65 of 120 system pairs are statistically separable at all.

## 7. Mechanism: which oracle does each system agree with?

Agreement rate between each system's verdict and each oracle's verdict on the 184 contested rows, **ignoring gold entirely**. This states the mechanism behind section 3 directly, and because it never touches the labels it cannot be an artefact of them. Bold marks each system's own vendor.

| System | Vendor | vs `claude-opus-4-8` | vs `gpt-5.5` | vs `gemini-3.1-pro-preview` | own-vendor excess (pp) |
|---|---|---:|---:|---:|---:|
| claude-opus5 | anthropic | **53.3** | 45.1 | 56.0 | **-2.6** |
| claude-sonnet5 | anthropic | **53.8** | 35.9 | 52.7 | **+4.2** |
| codex-gpt54 | openai | 41.8 | **50.0** | 51.6 | **+8.6** |
| codex-gpt54mini | openai | 46.2 | **42.4** | 43.5 | **+2.9** |
| codex-gpt55 | openai | 38.6 | **52.2** | 54.3 | **+11.0** |
| codex-gpt56luna | openai | 36.4 | **47.3** | 45.7 | **+11.6** |
| codex-gpt56sol | openai | 37.0 | **47.3** | 54.3 | **+6.9** |
| gemini-31pro | google | 46.7 | 39.7 | **58.2** | **+14.9** |
| gemini-35flash | google | 53.8 | 39.1 | **52.2** | **+5.7** |
| gemini-36flash | google | 52.7 | 41.8 | **52.2** | **+4.9** |
| opencode-ds4flash | — | 52.2 | 39.7 | 49.5 | — |
| opencode-ds4pro | — | 49.2 | 41.0 | 45.4 | — |
| opencode-glm52 | — | 53.3 | 41.3 | 48.4 | — |
| opencode-kimik2p7 | — | 44.6 | 41.3 | 39.1 | — |
| opencode-minimaxm3 | — | 44.0 | 40.8 | 39.1 | — |
| opencode-qwen37 | — | 42.9 | 39.7 | 43.5 | — |
| *baseline (mean of the 6 with no oracle)* | — | *47.7* | *40.6* | *44.2* | |

The last column is the excess agreement with a system's own vendor oracle, after subtracting how agreeable each oracle is to the six systems with no stake in it. That correction matters: the baseline row shows the oracles are far from equally agreeable (40.6% to 47.7%), so an uncorrected contrast would just reward belonging to the agreeable vendor.

Mean own-vendor excess over the 10 vendor systems: **+6.8 pp**, and it is positive for 9 of 10. Systems really do track their own vendor's oracle more closely than a disinterested system does. Note carefully what this is: *models agreeing with models*, established without reference to gold. It is the mechanism that makes section 3 possible, not by itself evidence that the labels are wrong.

## 8. What this does and does not establish

**Established.** Vendor alignment predicts score on the contested rows: +10.4 pp (permutation p = <0.001) beyond what row difficulty explains, and systems track their own vendor's oracle +6.8 pp more closely than a disinterested system does (section 7, measured without using gold at all). Because gold is recoverable as the ensemble's majority vote on almost every row (section 1), that alignment does convert into score. This is not a null result and the paper should not present it as one.

**Two explanations fit the same numbers, and this design cannot separate them:**

1. *Label bias (circularity proper).* Gold is pulled toward the vendor's idiosyncratic reading, so a same-vendor system is rewarded for sharing that idiosyncrasy. This is the critique as usually stated.
2. *Vendor error correlation (capability).* Same-vendor models share training data and inductive biases, so they fail on the same cases. An oracle dissents on the cases its vendor's models find hard; same-vendor systems then also get those cases wrong — and they would still get them wrong against flawless physician labels. Under this reading the gap measures real correlated weakness, not a rigged reference.

The placebo removes generic difficulty but not vendor-specific difficulty, which is exactly what explanation 2 predicts. Note that on the rows where a system's own vendor dissented, gold was set by the *other two* vendors — so the low score there is, if anything, the opposite of self-favouring.

**What would separate them:** re-scoring the contested rows against labels produced independently of all three vendors — the clinician-adjudicated subset is the natural instrument. If the vendor-alignment gap survives against physician labels, it is capability (explanation 2). If it collapses, it is label bias (explanation 1). That comparison is not run here because independent verdicts for these rows were not available to this script.

**What can be claimed now, and is the useful claim:**

- The effect cannot reach the 74% of rows whose label survives dropping any one vendor.
- It does not inflate any vendor's headline accuracy: dropping the contested rows entirely is worth +5.3 pp to the ten vendor systems and +5.5 pp to the six disinterested ones, so including them is worth **+0.2 pp to the vendor systems** — a small advantage in the circularity direction, not zero. Because a vendor is the lone dissenter on a large share of the contested rows, the effect largely redistributes rather than accumulates (section 6).
- Scored on only those rows the ordering is stable, not identical: Spearman 0.973, 4 of 16 systems hold their rank, 11 shift by one place and the largest move is 3, every shift between systems whose confidence intervals overlap. **The published ranking is not an artefact of who wrote the labels**, whichever explanation above is correct — and that, not the absence of an effect, is the defensible claim.
- The honest framing is a bounded, disclosed effect on a quarter of the rows with a stated identification limit, which is stronger than a null nobody believes.

