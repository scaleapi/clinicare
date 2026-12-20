# CliniCARE-Bench Nature Comms submission: figure scripts

Only the figures the submission actually uses, traced from `main.tex` in
`CliniCARE_Bench (30).zip` through its `\input` files, plus the Supplementary
Information (`nature/supplementary_information.tex`, linked from main.tex via xr).
Commented-out and `\iffalse` figures are excluded.

Run each one from inside its folder. Python 3 with matplotlib + numpy;
Fig 2's base generator also needs fontTools; the SVG renders need `rsvg-convert`.

The values in the scripts for Figs 1, 3, 4, 5, 6 and Supplementary Fig 4 are typed in from the
paper's tables on the corrected reference labels (Table 1, and the per-class and per-scenario
tables of the Supplementary Information); the figures in the revised paper are these scripts'
output. The style file uses Arial where it is installed and otherwise Arimo or Liberation Sans,
which have the same metrics; the revised paper's figures were rendered with Liberation Sans.

## Main text

| Fig | Label | Paper file | How to rebuild | Match to paper file |
|---|---|---|---|---|
| 1 | fig:abstention | fig_abstention_asymmetry_nature.pdf | `python3 fig_abstention_asymmetry.py` | the revised figure (corrected labels: n = 581 and 169) |
| 2 | fig:overview | fig1.pdf | `rsvg-convert -f pdf -o fig1.pdf aug4.svg` | same layout + text; icons drop out (see note) |
| 3 | fig:scenario | fig_scenario_accuracy_nature.pdf | `python3 fig_scenario_accuracy.py` | the revised figure (corrected labels) |
| 4 | fig:trap | fig_trap_adjusted_ARROW_nature.pdf | `python3 fig_trap_adjusted_ARROW.py` | the revised figure (corrected labels; adds the ±1 SE bars the caption describes) |
| 5 | fig:perclass | fig_perclass_f1_nature.pdf | `python3 fig_perclass_f1.py` | the revised figure (corrected labels) |
| 6 | fig:harness | fig_harness_precision_nature.pdf | `python3 fig_harness_precision.py` | the revised figure (x-axis label "Retrieved-evidence support"; panel b on the corrected-label accuracies, Spearman −0.33) |

## Supplementary Information

| Supp Fig | Label | Paper file | How to rebuild | Match to paper file |
|---|---|---|---|---|
| 1 | fig:scenario-anatomy | fig2.pdf | `rsvg-convert -f pdf -o fig2.pdf aug4AKI_Final.svg` | pixel-identical |
| 2 | fig:coverage | coverage_matrix.pdf | `cd figure_sources && python3 regenerate_result_figures.py` | same matrix, different page size (closest script, see note) |
| 3 | fig:citation-review-examples | (none) | typeset in LaTeX, no script | n/a |
| 4 | fig:cost | fig_cost_accuracy.pdf | `python3 fig_cost_accuracy_fixed.py` (rename output to fig_cost_accuracy.pdf) | the revised figure (corrected labels; three labels moved) |

Fig numbers follow the order of the figure environments in the source.

## Notes

- **Fig 2 and Supp Fig 1 were finished by hand in Excalidraw.** `base_generator/` holds the
  script that made the starting design (build_fig1.py, aug4_AKI_scale_gen.py, each writes an
  .excalidraw). That design was then edited in Excalidraw and exported as `aug4.svg` /
  `aug4AKI_Final.svg` (Aug 4), which were converted to the paper PDFs. The exports have no
  embedded Excalidraw scene, and the edited .excalidraw files are not on disk, so the SVGs
  are the exact sources.
- **Fig 2 icons:** rendering `aug4.svg` with today's rsvg-convert (2.61.1) drops its 37
  embedded icons. Keep the existing fig1.pdf unless the figure changes.
- **Supp Fig 2:** the paper's coverage_matrix.pdf (Aug 4) has no script on disk.
  regenerate_result_figures.py (Aug 7) draws the same matrix (same labels and dots) at a
  larger size. It also writes five other plots that the Nature version does not use.
- Paths were made relative (bundled fonts, outputs next to the scripts). No drawing changes.
- Data values are typed into the scripts from the August paper tables. Update them after
  the relabel and metric recompute before regenerating.
