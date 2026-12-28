# Evaluation and interpretation

## Population and endpoints

The unit is a car matched to an original YOLOv5s detection. Each system refines the same original detections. For an intersection area I, predicted area B and ground-truth area G, region recall is I/G, region precision is I/B and IoU is I/(B + G − I). The study averages per-object ratios. Full capture requires containment on all four sides.

| Open Images | Images | Cars matched | Author groups | Unmatched annotations | Unmatched detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, primary | 822 | 1,196 | 655 | 436 | 620 |
| Remaining test subset, exploratory | 227 | 319 | 181 | 101 | 154 |

The test subset served as a separate replication. Its observations and test statistics stay separate from validation. The analysis excludes unmatched objects and predictions. No end-to-end latency or AP result is claimed.

## Which practical tradeoff matters?

All differences below are percentage points in the matched sample. Each row compares the same fixed robust model to a complete reference system. This preserves the tradeoff each method actually delivers.

| Reference | Validation Δ recall | Δ precision | Δ IoU | Replication Δ recall | Δ precision | Δ IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original YOLOv5s | +0.563 | +0.169 | +0.667 | +0.485 | +0.365 | +0.812 |
| Target-refitted nearest-neighbor baseline | +0.439 | +0.065 | +0.480 | +0.391 | +0.290 | +0.658 |
| Candidate-only ablation | +0.157 | +0.383 | +0.513 | +0.132 | +0.522 | +0.598 |
| Visual-only ablation | +0.214 | −0.187 | +0.015 | +0.170 | −0.061 | +0.115 |
| Single expert | −0.051 | +0.062 | +0.009 | −0.029 | +0.021 | +0.002 |
| Same robust policy with transfer | +0.360 | +0.340 | +0.642 | +0.297 | +0.541 | +0.805 |

The clearest advantage of adding pixels appeared against the candidate-only model. Adding candidates to the visual model improved recall in both samples and cost some precision. A single expert performed similarly in mean IoU. For a precision-sensitive use case, the visual-only row is worth keeping in the comparison.

On validation, the robust policy improved IoU for 787 cars and reduced it for 381, with 28 remaining within the counting tolerance. Replication had 214 gains, 99 losses and six ties. Compared with the original detector, the net increase in cars at IoU ≥ 0.95 was 93 and 27. These descriptive counts measure the net change in the total reaching the threshold.

The [comparison rows](../results/summary.csv) identify the target-refitted nearest-neighbor approach as D/knn_refit. The [decision objectives](design.md) explain why the robust, calibrated and joint policies can give different answers from the same boundary predictions.

## What was locked

The fixed pair was LI Raw with LD Distributionally Robust, key A/M07. D denotes target-specific training. T uses a source representation followed by target-side adjustment. Both routes used target labels. The independent configuration used tier 4 candidate features, image input, the L4 coverage target and the mean of the five seed-specific coordinate outputs.

The development design combined 25 conditions, four feature tiers, two training routes, two image settings, four LI targets and six outputs (five seeds and an ensemble) with 670 configurations. This gives 9,600 blocks and 6,432,000 evaluation rows. Sixteen of the 25 conditions are VOC variants. Treating these conditions as independent replications would exaggerate the evidence.

Each independent sample has 2,691 aggregate rows. These include 1,341 historical rows, two sets of 660 proposals plus 10 controls, and another five comparisons per route. Several configurations share decisions. A high count of similar rows is weak evidence of generalization.

## Registered inference

Within each sample the study used paired differences clustered by author. For each component it took the larger of a one-sided cluster t p-value and a sign-resampling p-value. A multi-endpoint claim requires every component, so its p-value is the largest component p-value. Holm adjustment applies to the ten primary claims at family alpha 0.04. The stored component bounds also include one-sided Bonferroni lower limits for 84 components.

The comparison of D against T for the fixed pair passed, with Holm p = 0.00007139 in validation and 0.03414 in the separate replication. No other primary claim passed. No claim in the separate 2,680-comparison panel passed at family alpha 0.01. A lower-bound screen resolved 2,672 per sample. Eight lacked cluster support or had zero standard error. The screen avoided running unnecessary panel randomizations.

| Fixed D pair against the original | Validation change in pp | Adjusted lower bound | Replication change in pp | Adjusted lower bound |
| --- | ---: | ---: | ---: | ---: |
| Region recall | +0.563 | +0.369 | +0.485 | +0.118 |
| Region precision | +0.169 | −0.047 | +0.365 | −0.059 |
| IoU | +0.667 | +0.435 | +0.812 | +0.396 |

The original-detector comparison is one component set within a broader claim that also requires beating vertical expansion with residual correction. The fixed pair lost recall against that comparator. A positive point estimate for each metric against the original is insufficient for the broader claim.

See [validation](../results/validation_claims.csv), [replication](../results/test_claims.csv), [component estimates](../results/intervals.csv) and the [frozen design summary](../results/study.json).

## What the exploratory checks add

- At the same LI Constrained Joint limit, calibrated gain reduced the count of IoU losses exceeding two percentage points from 106 to 14 in validation and 30 to 3 in replication. Improvements of that size also fell from 202 to 99 and from 50 to 27. The gain is a reduction in downside risk.
- The fixed robust decision had higher average IoU than all 1,341 historical rows in both samples. It improved all three means against the same 448 historical rows. Its IoU margins over the selected single expert were only 0.0089 and 0.0016 pp. No equivalence claim follows.
- LI Raw fully contained 434 of the 468 validation cars missed by the envelope of the anchor and all retained candidates. The replication counts were 116 of 122. A one-pixel containment tolerance still left 287 and 76 recoveries. LI Raw used more area. Only 2.12% and 2.91% of the gross normalized ground-truth area newly recovered by the final robust decision was outside the envelope.
- Under the matched development setting, 45 configurations had positive average changes for all three metrics in all 25 conditions and both separate samples. All used the calibrated gain family. Nine retained margins above 0.01 pp everywhere. Zero retained margins above 0.05 pp. This post hoc screen never replaced the fixed model.
- When all 32 candidate slots were occupied, mean region precision for the robust decision decreased by 0.472 and 0.507 pp. The observation persisted after matching the group mix on box size, frame proximity and confidence. It cannot establish that discarding candidates helps.

The [results archive](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-results-v0.2.0.zip) provides the two 2,691-row tables, diagnostics 01, 02, 04, 20 through 22 and 27 through 29, and the full aggregate component tables. The numerical verifier checks stored values. Re-running the randomization tests would require the underlying cluster observations.
