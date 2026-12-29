# Localization Inflation and Deflation

A detector can find a car and still cut off the front bumper. A lower-scoring proposal may locate the bumper more accurately even if it includes too much road. This project uses those proposals and the pixels along each edge to refine the original box without retraining the detector.

On 1,196 matched cars in Open Images validation, the number of boxes with an intersection over union (IoU) of at least 0.95 rose from 194 to 287. Of the original detections, 121 crossed that threshold after refinement and 28 fell below it. Mean IoU improved from 85.80% to 86.47%.

[Pretrained models](docs/weights.md) · [Method](docs/design.md) · [Evaluation](docs/evaluation.md) · [Report design and comparisons](docs/report/) · [Release files](https://github.com/ReviveCoding/localization-inflation-deflation/releases/tag/v0.2.1)

## How it works

Localization Inflation (LI) estimates how far each edge might need to move. Given 100 plausible expansions, the LI Raw solver finds the smallest rectangle that contains at least 95 of them. It counts a miss once even if several edges fall short.

Localization Deflation (LD) estimates the object boundaries from the original detection, nearby proposals and two image strips per edge. The network makes this estimate before it sees the search limits. The same predictions can therefore be used to compare different limits or decision rules.

![A detector box and nearby proposals, the LI search region, and the final LD box in the same image coordinates.](docs/example.svg)

On validation, the calibrated LI Raw search region covered the entire annotated car in 434 of the 468 cases where the rectangle enclosing all retained proposals and the detector box fell short. The search region averaged 2.632 times the detector box area. After LD, the final box averaged 1.006 times that area.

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

| Sample | Model | Region recall | Region precision | Mean IoU | IoU ≥ 0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | YOLOv5s | 92.700% | 92.264% | 85.801% | 194 / 1,196 |
| Validation | LI Raw + robust LD | 93.262% | 92.433% | 86.468% | 287 / 1,196 |
| Replication | YOLOv5s | 93.456% | 92.640% | 86.737% | 59 / 319 |
| Replication | LI Raw + robust LD | 93.941% | 93.005% | 87.549% | 86 / 319 |

The choice of decision rule mattered most when a correction risked making a good box worse. With the same search region, calibrating the predicted gain cut the number of validation boxes that lost more than two IoU percentage points from 106 to 14. The number gaining more than two points also fell, from 202 to 99.

![High-overlap counts compare robust LD with YOLOv5s. Loss counts compare calibrated and uncalibrated search under identical limits.](docs/results.svg)

Target-specific training outperformed transfer with target calibration on all three mean overlap metrics in both samples after correction for multiple comparisons. Against the original detector, the adjusted lower bound for the precision change fell below zero. The study measures localization on matched cars and excludes missed detections and false positives.

[Results by decision rule](docs/evaluation.md) · [Development conditions](results/development.csv) · [Statistical tests](lild/statistics.py)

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

[Release notes](RELEASE_NOTES.md) · [Citation](CITATION.cff)
