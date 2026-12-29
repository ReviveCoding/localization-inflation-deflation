# Risk-Aware Localization Inflation and Deflation

How far should a detector search for a missed edge? When does shifting that edge make the box worse? The [report design](LI_LD_Report_Design.pdf) separates these questions by holding one stage fixed and changing the other.

These materials document the design of the technical report and its supporting comparisons. The [outline](latex/Report_plan.md) lists the planned sections, figures and proofs. All numerical results come from [v0.2.1](https://github.com/ReviveCoding/localization-inflation-deflation/releases/tag/v0.2.1).

## Files

| File | Use |
| --- | --- |
| [Report design](LI_LD_Report_Design.pdf) | Review the proposed analysis, assumptions and evidence by comparator. |
| [Comparison tables](latex/comparison_tables.pdf) | Read the 12 numerical panels in five pages. |
| [Offline comparison tool](https://github.com/ReviveCoding/localization-inflation-deflation/raw/refs/heads/main/docs/report/LI_LD_Comparisons.html) | Download the HTML file and open it locally. Search by method or study ID, select a row for details or export a filtered CSV. |
| [LaTeX package](https://github.com/ReviveCoding/localization-inflation-deflation/raw/refs/heads/main/docs/report/LI_LD_LaTeX.zip) | Download the editable tables, outline and Python scripts. [Browse the source](latex/) for build instructions. |

## Reading the results

Each difference uses the same cars in both methods. The original YOLOv5s box had to match an annotated car at IoU ≥ 0.50 before refinement. Open Images validation is the primary sample. The remaining test subset is a separate exploratory replication.

| Comparison | Validation, 1,196 cars | Replication, 319 cars | What changes |
| --- | ---: | ---: | --- |
| LI Raw + robust LD vs. YOLOv5s | +0.667 pp | +0.812 pp | Mean IoU |
| LI Raw + robust LD vs. nearest neighbors with a decision rule | +0.822 pp | +1.049 pp | Mean IoU |
| LI Raw + robust LD vs. refitted vertical expansion | +1.034 pp | +1.104 pp | Mean IoU |
| LI Raw vs. TreeRank, with robust LD fixed | 24.61% less | 30.35% less | Mean search area relative to the detector box |
| Calibrated vs. uncalibrated search, with Constrained Joint limits fixed | 106 to 14 | 30 to 3 | Cars losing more than two IoU percentage points |

The adjusted lower bounds for recall, precision and IoU were positive against the earlier nearest-neighbor decision rule and refitted vertical expansion in both samples. Against YOLOv5s, the precision bounds included zero. TreeRank fully contained more annotations before refinement. Calibrating the decision rule also reduced large gains.

## Statistical scope

Panel 14 gives simultaneous lower bounds for individual differences. The [registered tests](../evaluation.md#statistical-tests) also asked whether a single model improved every required metric against every comparator in a set. Only direct target training versus adapted transfer passed the joint test in both samples. Both training routes used target labels.

The offline table excludes the selected model from 2,691 rows, leaving 2,690 alternatives. Several settings produce identical decisions. The separate secondary analysis contained 2,680 prespecified claims and had no rejections. The [study record](../../results/study.json) gives the counts for each sample.
