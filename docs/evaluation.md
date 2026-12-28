# Car localization on Open Images

The study compares refinements of the same YOLOv5s detections. Each detection had to match an annotated car at IoU ≥ 0.5 before refinement. A change in the box could neither add a match nor remove one from the analysis.

| Sample | Images | Matched cars | Image authors | Unmatched annotations | Unmatched detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 822 | 1,196 | 655 | 436 | 620 |
| Test subset | 227 | 319 | 181 | 101 | 154 |

Validation was the primary sample. The remaining test subset served as an exploratory replication. All estimates and tests were computed separately for the two samples.

For a predicted box of area $B$, an annotated box of area $G$ and intersection area $I$, region recall is $I/G$, region precision is $I/B$ and IoU is $I/(B+G-I)$. Each matched car contributes one observation to the mean. Full capture requires the predicted box to contain all four sides of the annotation. Unmatched annotations and detections do not enter these metrics.

## Decision rules

The prespecified model combined LI Raw with distributionally robust LD (`D/A/M07`). The network used tier 4 candidate features and image strips. The search region used the L4 calibration. Each of five independently trained models produced a box, and the evaluation used the mean of their coordinates.

| Sample | Method | Recall (%) | Precision (%) | IoU (%) | IoU loss > 2 pp |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | YOLOv5s | 92.700 | 92.264 | 85.801 | n/a |
| | LI Raw + robust LD | 93.262 | 92.433 | 86.468 | 96 |
| | LI Raw + calibrated gain | 92.959 | 92.486 | 86.229 | 14 |
| | LI Raw + joint risk constraints | 93.378 | 92.327 | 86.482 | 67 |
| | Single expert | 93.313 | 92.371 | 86.459 | 102 |
| | Visual input only | 93.048 | 92.620 | 86.453 | 24 |
| Replication | YOLOv5s | 93.456 | 92.640 | 86.737 | n/a |
| | LI Raw + robust LD | 93.941 | 93.005 | 87.549 | 20 |
| | LI Raw + calibrated gain | 93.667 | 92.859 | 87.136 | 3 |
| | LI Raw + joint risk constraints | 94.011 | 92.788 | 87.427 | 14 |
| | Single expert | 93.969 | 92.983 | 87.547 | 24 |
| | Visual input only | 93.770 | 93.066 | 87.434 | 3 |

A loss is a drop in IoU of more than two percentage points relative to the original detection. The joint risk rule gave the highest recall among the rows shown. Calibrated gain made fewer large errors. A single expert came within 0.009 percentage points of robust LD in mean IoU on both samples.

For robust LD, IoU improved for 787 validation cars, fell for 381 and stayed within the counting tolerance for 28. Replication yielded 214 improvements, 99 declines and six ties. At the 0.95 IoU threshold, 121 validation boxes crossed upward and 28 crossed downward. The corresponding counts were 29 and two in replication.

## Contributions of image and candidate evidence

Each entry is the mean difference in percentage points between the prespecified model and the named reference. Positive values favor the prespecified model. Differences were calculated before rounding.

| Reference | Validation Δ recall | Δ precision | Δ IoU | Replication Δ recall | Δ precision | Δ IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original YOLOv5s | +0.563 | +0.169 | +0.667 | +0.485 | +0.365 | +0.812 |
| Nearest-neighbor model refitted on target data | +0.439 | +0.065 | +0.480 | +0.391 | +0.290 | +0.658 |
| Candidates only | +0.157 | +0.383 | +0.513 | +0.132 | +0.522 | +0.598 |
| Image strips only | +0.214 | −0.187 | +0.015 | +0.170 | −0.061 | +0.115 |
| Single expert | −0.051 | +0.062 | +0.009 | −0.029 | +0.021 | +0.002 |
| Robust LD with transfer | +0.360 | +0.340 | +0.642 | +0.297 | +0.541 | +0.805 |

Image strips accounted for much of the IoU gain over the candidate-only model. Adding candidates to the visual model improved recall in both samples at a small cost in precision. The nearest-neighbor comparison uses `D/knn_refit` in the [summary table](../results/summary.csv).

## Statistical tests

The study compared training directly on the target dataset (D) with fitting on source data and adapting to the target (T). Both used target labels. D improved recall, precision and IoU relative to T, with Holm-adjusted p-values of 0.00007139 on validation and 0.03414 on replication. This comparison was the only one of the ten primary hypotheses to pass in both samples.

The following one-sided lower bounds account for all 84 primary component estimates within each sample.

| Change from YOLOv5s | Validation (pp) | Lower bound | Replication (pp) | Lower bound |
| --- | ---: | ---: | ---: | ---: |
| Region recall | +0.563 | +0.369 | +0.485 | +0.118 |
| Region precision | +0.169 | −0.047 | +0.365 | −0.059 |
| IoU | +0.667 | +0.435 | +0.812 | +0.396 |

The precision bounds include zero. The registered comparison also required improvement over vertical expansion with residual correction, which had higher recall. The evidence therefore falls short of a simultaneous improvement on every endpoint against these baselines.

The tests use paired differences clustered by image author. Each endpoint takes the larger p-value from a one-sided cluster t test and a sign-resampling test. A claim that requires improvement on every endpoint takes the largest component p-value. Holm correction controls the ten primary claims at a family level of 0.04. The bounds above use the Bonferroni correction.

No comparison in the separate panel of 2,680 passed at a family level of 0.01. In each sample the lower-bound screen ruled out 2,672 comparisons. Eight had too few supporting clusters or zero standard error.

[Primary validation tests](../results/validation_claims.csv) · [Replication tests](../results/test_claims.csv) · [Component estimates](../results/intervals.csv) · [Study record](../results/study.json)

## Search limits and calibration

The calibrated LI Raw rectangle fully contained 434 of 468 validation cars and 116 of 122 replication cars that extended beyond the envelope of the detector box and its retained candidates. With a one-pixel tolerance, the counts were 287 and 76. Only 2.12% and 2.91% of the total normalized ground-truth area recovered by the final robust decision lay outside that envelope. Most of the recovered area was already within reach of the proposals.

A separate comparison held the Constrained Joint search region fixed and varied the [gain adjustment](design.md). Both rules used the same uncertainty penalty.

| Sample | Search | IoU gains > 2 pp | IoU losses > 2 pp |
| --- | --- | ---: | ---: |
| Validation | Uncalibrated | 202 | 106 |
| | Calibrated | 99 | 14 |
| Replication | Uncalibrated | 50 | 30 |
| | Calibrated | 27 | 3 |

Calibration reduced the frequency of large changes in both directions. Among boxes with all 32 candidate slots occupied, robust LD reduced precision by 0.472 percentage points on validation and 0.507 on replication. The pattern persisted after accounting for box size, proximity to the frame and detection confidence. These observations do not establish whether discarding proposals would help.

## Development experiments

The [25 conditions](../results/conditions.csv) include 16 overlapping VOC settings. Across these conditions, LI Raw with robust LD improved mean recall and IoU over the detector in all 25 and improved precision in four. The calibrated-gain variant improved all three means in 24 conditions. These counts describe the tested settings. They cannot be interpreted as 25 independent replications.

The full design crossed 25 conditions, four feature tiers, two training routes, two image settings, four LI targets and six outputs (five seeds and their ensemble). This yielded 9,600 blocks of 670 configurations, or 6,432,000 evaluation rows.

Each independent sample has 2,691 rows. The study retained 1,341 earlier configurations and evaluated 660 proposed combinations, ten controls and five additional comparisons per training route. Some configurations produce identical decisions. The prespecified robust model exceeded all 1,341 earlier configurations in mean IoU on both samples and exceeded the same 448 on all three means.

In an exploratory analysis, 45 configurations improved all three means in every development setting and both independent samples. All used calibrated gain. Requiring a minimum advantage of 0.01 percentage points left nine configurations. At 0.05 points none remained. The prespecified model stayed fixed throughout.

The [results archive](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-results-v0.2.1.zip) includes the full comparison tables and diagnostic analyses. Recomputing the resampling tests requires the underlying author-level observations.
