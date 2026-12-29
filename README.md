# Localization Inflation and Deflation

Developed by [Jinwoo Bae](CITATION.cff) · [Quick start](#run-the-pretrained-model) · [Benchmark comparisons](#benchmark-comparisons) · [Downloads](#downloads)

A detector can find a car and still cut off the front bumper. A lower-scoring proposal may locate the bumper more accurately even if it includes too much road. This project uses those proposals and the pixels along each edge to refine the original box without retraining the detector.

On 1,196 matched cars in Open Images validation, the number of boxes with an intersection over union (IoU) of at least 0.95 rose from 194 to 287. Of the original detections, 121 crossed that threshold after refinement and 28 fell below it. Mean IoU improved from 85.80% to 86.47%.

[Pretrained models](docs/weights.md) · [Method](docs/design.md) · [Evaluation](docs/evaluation.md) · [Report design and comparisons](docs/report/) · [Release files](https://github.com/ReviveCoding/localization-inflation-deflation/releases/tag/v0.2.1)

## Key results

| Result | Comparison | Evaluation |
| --- | --- | --- |
| [47.9% more boxes at IoU ≥ 0.95](#results-on-matched-cars) | LI Raw + robust LD vs. YOLOv5s | Open Images validation |
| [24.61% smaller mean search area](#how-it-works) | LI Raw vs. TreeRank with robust LD fixed | Open Images validation |
| [86.8% fewer boxes losing over 2 pp of IoU](#reliability-and-risk-control) | Calibrated vs. uncalibrated gain | Open Images validation |
| [77.8% fewer boxes losing over 5 pp of IoU](#reliability-and-risk-control) | Risk-constrained vs. risk-neutral selection | Open Images validation |
| [All three metrics improved in 24 of 25 settings](#cross-dataset-evaluation) | LI Raw + calibrated gain vs. the original detector | Seven development datasets |
| [14,400 of 14,400 predictions matched](#implementation-and-reproducibility) | Exported models vs. original checkpoints | Synthetic inputs |

Loss thresholds are in percentage points (pp) of IoU relative to the original YOLOv5s box. Each loss comparison holds the search limits fixed.

## Technical contributions

- The [proposal encoder](lild/net12.py) groups overlapping proposals at IoU ≥ 0.90. For each of up to 32 proposals, it learns whether the box belongs to the same car and how reliable each edge is.
- [Bidirectional cross-attention](lild/net12.py) uses four heads to combine proposal geometry with image strips at two scales. A proposal that locates the bumper accurately can influence that edge even if its opposite edge is misplaced.
- The [minimum-area solver](docs/design.md#minimum-area-search-region) must cover at least 95 of 100 sampled boxes. Each side must therefore reach its sixth-largest sampled offset. Testing at most 6⁴ = 1,296 rectangles gives an exact solution.
- [Distributionally robust LD](docs/design.md#decision-rules) scores each correction across 128 samples of the four edges. It weights average gain at 75% and the mean of the worst 5% of gains at 25%, then penalizes uncertain edge movements. Gain averages changes in region recall, region precision and IoU.
- A separate [gain calibration model](lild/policy.py) learns from out-of-fold prediction errors for each metric. The calibrated rule scores a move by the smallest of its three uncertainty-adjusted gains.

## How it works

Localization Inflation (LI) estimates how far each edge might need to move. Given 100 plausible expansions, the LI Raw solver finds the smallest rectangle that contains at least 95 of them. It counts a miss once even if several edges fall short.

Localization Deflation (LD) estimates the object boundaries from the original detection, nearby proposals and two image strips per edge. The network makes this estimate before it sees the search limits. The same predictions can therefore be used to compare different limits or decision rules.

![A detector box and nearby proposals, the LI search region, and the final LD box in the same image coordinates.](docs/example.svg)

On validation, the calibrated LI Raw search region covered the entire annotated car in 434 of the 468 cases where the rectangle enclosing all retained proposals and the detector box fell short. The search region averaged 2.632 times the detector box area. After LD, the final box averaged 1.006 times that area.

With robust LD fixed, [LI Raw reduced mean search area relative to TreeRank](docs/design.md#separating-boundary-estimates-from-search-limits) by 24.61% on validation and 30.35% on the test subset. Each area was normalized by the original box area. TreeRank fully enclosed more annotations, but the final coordinates were identical for 1,190 of 1,196 validation cars and 318 of 319 test cars.

## Run the pretrained model

Use Python 3.11 or 3.12 and a C++17 compiler with OpenMP. On Linux, install g++. On Windows, run the commands from an x64 Visual Studio Developer Command Prompt.

```sh
git clone https://github.com/ReviveCoding/localization-inflation-deflation.git
cd localization-inflation-deflation
python -m pip install -r requirements-learning.txt
curl -fLO https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-starter-v0.2.1.zip
python -m lild.infer lild-starter-v0.2.1.zip
```

The first run compiles the solver. The example uses a synthetic image and expansion scenarios with five trained LD models. It runs on CPU and prints the original box, search region and refined box in pixels.

For a [photograph and saved detections](docs/weights.md#input-format), supply the image, the original box, associated proposals and either a search rectangle or 100 expansion scenarios. The release includes the refinement models. The detector and the training records used to generate the study's search regions are separate dependencies.

## Results on matched cars

The study used YOLOv5s detections and fixed the combination of LI Raw and robust LD before evaluating either sample. The replication used a separate subset of Open Images test data.

Each box matched an annotated car at IoU ≥ 0.50 before refinement. Region recall and region precision divide the overlap by the annotated and predicted areas, respectively. The test subset serves as an exploratory replication.

| Sample | Model | Region recall | Region precision | Mean IoU | IoU ≥ 0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | YOLOv5s | 92.700% | 92.264% | 85.801% | 194 / 1,196 |
| Validation | LI Raw + robust LD | 93.262% | 92.433% | 86.468% | 287 / 1,196 |
| Replication | YOLOv5s | 93.456% | 92.640% | 86.737% | 59 / 319 |
| Replication | LI Raw + robust LD | 93.941% | 93.005% | 87.549% | 86 / 319 |

### Benchmark comparisons

The table reports mean IoU gains for LI Raw + robust LD over each [reference method](results/summary.csv) on the same cars. Differences use unrounded means.

| Reference method | Validation ΔIoU (pp) | Replication ΔIoU (pp) |
| --- | ---: | ---: |
| YOLOv5s without refinement | +0.667 | +0.812 |
| Nearest-neighbor expansion with a decision rule | +0.822 | +1.049 |
| Refitted nearest-neighbor expansion | +0.480 | +0.658 |
| Refitted vertical expansion | +1.034 | +1.104 |
| Proposal features without image strips | +0.513 | +0.598 |
| Source training followed by target adaptation | +0.642 | +0.805 |

Against the nearest-neighbor decision rule and refitted vertical expansion, [all 12 lower bounds](docs/report/latex/comparison_tables.pdf) for gains in region recall, region precision and IoU were positive across both samples. The Bonferroni correction covered 84 estimates per sample (panel 14).

LI Raw + robust LD achieved higher mean IoU than [all 1,341 earlier project configurations](docs/evaluation.md#development-experiments) in both samples. It also surpassed the same 448 configurations on all three metrics in both samples.

<details>
<summary>What did expansion and individual edges contribute?</summary>

Allowing robust LD to move beyond the original box instead of confining it to that box improved mean IoU by 0.224 pp on validation and 0.317 pp on replication. Region recall rose by 0.959 and 0.911 pp, while region precision fell by 0.709 and 0.577 pp.

Among cars extending beyond the detector and proposal bounds, mean IoU improved over YOLOv5s by 0.820 pp on 468 validation cars and 1.189 pp on 122 replication cars.

A Shapley decomposition averaged each edge’s contribution over all 24 update orders. Left and right edges accounted for 57.2% of the mean IoU gain on validation and 66.9% on replication. See [panel 18](docs/report/latex/comparison_tables.pdf) and the [underlying results](#downloads).

</details>

## Cross-dataset evaluation

The five-model ensemble using LI Raw and calibrated gain improved all three metrics over the original detector in 24 of 25 development settings. Individual models improved all three in 18 to 22 settings.

Each row averages the [calibrated-gain results](results/development.csv) across that dataset’s settings. Models were fitted separately for each setting. The 16 PASCAL VOC settings overlap, so the last row gives each dataset equal weight.

| Dataset | Settings | Δ region recall (pp) | Δ region precision (pp) | Δ mean IoU (pp) |
| --- | ---: | ---: | ---: | ---: |
| BDD100K | 2 | +0.379 | +0.343 | +0.549 |
| Cityscapes | 1 | +0.848 | +0.791 | +1.354 |
| COCO 2017 | 1 | +0.010 | −0.015 | +0.010 |
| KITTI | 2 | +1.369 | +1.226 | +1.931 |
| Open Images | 2 | +0.186 | +0.181 | +0.335 |
| PASCAL VOC | 16 | +0.078 | +0.045 | +0.112 |
| VisDrone | 1 | +1.192 | +1.148 | +1.891 |
| Equal weight per dataset | 25 | +0.580 | +0.531 | +0.883 |

The [robust LD ensemble](docs/evaluation.md#development-experiments) improved mean IoU and region recall over the detector in all 25 settings and region precision in four. Its mean IoU exceeded that of its best individual model in every setting.

## Reliability and risk control

Both comparisons use fixed Constrained Joint search limits. The first changes how the model estimates gains. The second changes how it selects a box.

The choice of decision rule mattered most when a correction risked making a good box worse. With the same search region, calibrating the predicted gain cut the number of validation boxes that lost more than two IoU percentage points from 106 to 14. The number gaining more than two points also fell, from 202 to 99.

![High-overlap counts compare robust LD with YOLOv5s. Loss counts compare calibrated and uncalibrated search under identical limits.](docs/results.svg)

Switching from risk-neutral to [risk-constrained selection](results/summary.csv) reduced the number of boxes losing more than five IoU percentage points from 36 to 8 on validation and from 11 to 4 on replication. Region precision rose by 0.783 and 0.775 pp, respectively, while region recall fell by 0.536 and 0.469 pp.

### Statistical checks

Target-specific training outperformed transfer with target calibration on all three mean overlap metrics in both samples after correction for multiple comparisons. Against the original detector, the adjusted lower bound for the precision change fell below zero. The study measures localization on matched cars and excludes missed detections and false positives.

Both training routes used target labels. The [paired tests](docs/evaluation.md#statistical-tests) grouped detections by photographer. Only the training comparison passed in both samples after Holm adjustment across ten prespecified joint tests (validation p = 0.0000714, replication p = 0.03414).

[Results by decision rule](docs/evaluation.md) · [Development conditions](results/development.csv) · [Statistical tests](lild/statistics.py)

## Implementation and reproducibility

The [C++17 solver](lild/policy.cpp) uses OpenMP to score and select box corrections in parallel on CPU. The [export check](docs/weights.md#export-verification) compared 80 networks on three synthetic detections, three search regions per detection and 20 decision rules. All 14,400 predicted boxes matched their original checkpoints exactly. The LI calibration tables for YOLOv5s and YOLOv5m also reproduced all 240 reference outputs.

A separate Windows CPU check used the first 12 matched cars in each Open Images sample. The largest absolute difference from the archived robust LD offsets was 1.124 × 10⁻⁷ of the original box width or height.

## Downloads

| File | Contents |
| --- | --- |
| [Starter weights, 2.1 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-starter-v0.2.1.zip) | Five visual LD models and their fitted decision rules |
| [All weights, 25.7 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-weights-v0.2.1.zip) | 80 LD models including the starter set, 320 decision heads and LI calibration tables for YOLOv5s and YOLOv5m |
| [Results, 5.7 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-results-v0.2.1.zip) | 55 analysis tables, test results for each sample and an offline verification script |
| [Report design](docs/report/LI_LD_Report_Design.pdf) | Study outline, mathematical results and comparisons with individual baselines |
| [Comparison tables](https://github.com/ReviveCoding/localization-inflation-deflation/raw/refs/heads/main/docs/report/LI_LD_Comparisons.html) | Download and open locally to explore 2,690 alternatives and export filtered results |
| [LaTeX source](https://github.com/ReviveCoding/localization-inflation-deflation/raw/refs/heads/main/docs/report/LI_LD_LaTeX.zip) | [Twelve table panels](docs/report/latex/comparison_tables.pdf), the report outline and scripts to rebuild the tables |

## Source and tests

The [Python interface](docs/method.md) covers [candidate features](lild/features13.py), [image sampling](lild/patch.py), [LI Raw](lild/raw.py) and [ten other LI policies](lild/li15.py). The [boundary network](lild/net12.py) supplies joint samples to the [decision heads](lild/policy.py) and the [C++ solver](lild/policy.cpp).

```sh
python verify.py
python -m unittest discover -v
```

The first command checks the bundled results using only the Python standard library. Set `LILD_WEIGHTS` to the full weight ZIP before running the tests to exercise all 80 models.

## Citation

Jinwoo Bae. [Localization Inflation and Deflation, version 0.2.1](https://github.com/ReviveCoding/localization-inflation-deflation/releases/tag/v0.2.1).

[Release notes](RELEASE_NOTES.md) · [Citation](CITATION.cff)
