# Risk-Aware Localization Inflation and Deflation

## Contents

The [five-page PDF](comparison_tables.pdf) contains 12 LaTeX panels. Use them individually or compile the [collection](comparison_tables.tex). The [report outline](Report_plan.md) describes the figures, appendix and related papers.

## Typeset the included tables

Run the following command in this folder with XeLaTeX, geometry, booktabs and amsmath installed.

~~~sh
xelatex -halt-on-error -interaction=nonstopmode comparison_tables.tex
~~~

The main manuscript can include individual files with a command such as `\input{tables/t02a}`. Each file sets its own title, note and tabular environment. The numbers refer to the planned manuscript exhibits.

## Rebuild the numerical panels

The prebuilt tables require no downloads. To regenerate them, place [lild-results-v0.2.1.zip](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-results-v0.2.1.zip) next to study.py or point the LILD_RESULTS environment variable to that archive. Run the following command with Python 3.11 or newer. It replaces the twelve files in the tables folder.

~~~sh
python make_tables.py
~~~

The script checks SHA-256 before reading and uses the Python standard library. Keep any edits to the generated panels in a separate directory.

Archive SHA-256

~~~text
fcba8dcc43290ea88330eb7626b51a041c7a068cc447d264d16b0a6b37cdc338
~~~

## Panel sources

| Panels | Source in the result archive |
| --- | --- |
| 2A and 2B | tables/validation_2691.csv and tables/test_2691.csv |
| 2C | Same two tables. All within-limit comparisons use ConstrainedJoint. Controls 1 to 8 use M07. Controls 9 and 10 use M06 and M10 respectively. |
| 2D | tables/independent_LI_to_LD.csv with route D and M07 |
| 13 and 16 | tables/all_5382_object_counts.csv and both sample tables |
| 14 | inference/validation/primary_effects.csv and inference/test/primary_effects.csv |
| 15 | diagnostics/08_threshold_transitions.csv |
| 17 | tables/independent_LI_to_LD.csv, restricted to A/M07 |
| 18 | diagnostics/05_four_edges.csv |
| 19 | diagnostics/12_dev_matched_33500.csv and diagnostics/27_dev_seeds_and_independent.csv |
| 20 | diagnostics/26_loss_scenarios.csv |

## Interpret the evidence

The focal system is D/A/M07. D denotes direct target training. A is LI Raw at calibration level L4. M07 is the robust decision rule. M06 and M10 illustrate alternative objectives. T uses source training with labeled target adaptation.

Validation and replication are separate analyses. The 2,690 alternatives exclude the focal system. This count is distinct from the 2,680 prespecified secondary claims. The estimates are conditional on a car already matched to a detection. The script checks aggregate arithmetic. It does not rerun training, resampling or model selection.
