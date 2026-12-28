# Localization Inflation and Deflation

Refine a detector's bounding boxes using lower-confidence candidates and pixels near each edge. Keep the detector fixed. Choose how far a correction can travel and how much risk to accept when moving a boundary.

[Run the pretrained models](docs/weights.md) · [Download weights](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-weights-v0.2.0.zip) · [Design and related work](docs/design.md) · [Evaluation](docs/evaluation.md) · [Get the results](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-results-v0.2.0.zip)

## How many boxes fit tightly?

On Open Images validation, the fixed model raised the number of matched cars with IoU ≥ 0.95 from 194 to 287. That is 93 additional tight boxes, a 47.9% relative increase. A separate exploratory replication went from 59 to 86. Both samples also showed higher mean region recall, region precision and IoU than the original YOLOv5s boxes.

![The fixed model increased the number of high-overlap boxes. In a separate comparison with the same search region, calibrating predicted gains reduced large losses from 106 to 14 and from 30 to 3.](docs/results.svg)

The two comparisons answer different questions. The left panel tests the fixed robust policy against the detector. The right panel holds the search region fixed and tests the effect of calibrating predicted gains. Calibrated search avoided many large losses and made fewer large improvements. [See the paired counts and tradeoffs.](docs/evaluation.md)

## What the method adds

A weak candidate can be informative about one edge even when its box fits the object poorly. LI and LD use this evidence at two different points in the decision.

1. Localization Inflation (LI) sets a search region. LI Raw finds a minimum-area rectangle covering at least 95 of 100 joint expansion scenarios. Four edges that miss the same scenario count as one failure. On validation, calibrated LI Raw fully contained 434 of the 468 matched cars that extended beyond the original box and all retained candidates combined.
2. Localization Deflation (LD) estimates the four boundaries from the original detection, candidate geometry and image strips. The network runs before the search limit is applied. One set of boundary predictions can therefore support several search regions and decision rules.
3. The decision rule controls the tradeoff. Robust LD rewards improvements that survive unfavorable boundary scenarios. Calibrated gain learns when a proposed shift looks better in simulation than it does on held-out training groups. Joint risk constraints offer another choice when missed area is costly.

![Three views of the same synthetic anchor, joint search region and refined box](docs/example.svg)

On validation, the LI Raw search area averaged 2.632 times the anchor area. After robust LD, the average was 1.006 times. This separation gives the model room to recover missing edges while keeping the final box close in size to the detector's prediction. [How the optimization works](docs/design.md)

## Run the five-model ensemble

Start with Python 3.11 or 3.12 and a C++17 compiler with OpenMP. Use g++ on Linux or the x64 Visual Studio Developer Command Prompt on Windows. The first inference compiles the solver. No GPU, dataset or detector download is needed for the example.

```sh
git clone https://github.com/ReviveCoding/localization-inflation-deflation.git
cd localization-inflation-deflation
python -m pip install -r requirements-learning.txt
curl -fL -O https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-starter-v0.2.0.zip
python -m lild.infer lild-starter-v0.2.0.zip
```

This runs the fitted LD ensemble on a synthetic image with generated LI scenarios. It prints the original, search and refined boxes in XYXY pixels. For your own images, supply detections, associated candidates and an outer region or expansion scenarios. [Input format and examples](docs/weights.md)

| Download | What you can do |
| --- | --- |
| [Starter weights, 2.1 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-starter-v0.2.0.zip) | Run the five target-trained visual models and their fitted decisions |
| [Complete weights, 25.7 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-weights-v0.2.0.zip) | Compare 80 networks across two training routes, four feature tiers, two visual settings and five seeds. Includes the starter set and two LI calibrations |
| [Aggregate results, 5.7 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-results-v0.2.0.zip) | Inspect 55 analysis tables and verify the registered claims and component estimates offline |

## Evidence across datasets

The fixed combination of LI Raw and robust LD improved mean IoU and region recall over the detector in 25 of 25 development conditions. The calibrated-gain variant improved all three means in 24 of 25. These are descriptive counts across related settings, including 16 VOC variants. [Per-condition measurements](results/development.csv)

| Open Images sample | Method | Region recall (%) | Region precision (%) | IoU (%) |
| --- | --- | ---: | ---: | ---: |
| Validation, 1,196 cars | YOLOv5s | 92.700 | 92.264 | 85.801 |
| | LI Raw + robust LD, fixed | 93.262 | 92.433 | 86.468 |
| | LI Raw + calibrated gain | 92.959 | 92.486 | 86.229 |
| | LI Raw + joint risk constraints | 93.378 | 92.327 | 86.482 |
| | Single expert control | 93.313 | 92.371 | 86.459 |
| Replication, 319 cars | YOLOv5s | 93.456 | 92.640 | 86.737 |
| | LI Raw + robust LD, fixed | 93.941 | 93.005 | 87.549 |
| | LI Raw + calibrated gain | 93.667 | 92.859 | 87.136 |
| | LI Raw + joint risk constraints | 94.011 | 92.788 | 87.427 |
| | Single expert control | 93.969 | 92.983 | 87.547 |

The strongest registered finding concerns training. Target-specific fitting improved all three metrics over source training with target adaptation for the fixed configuration. Holm-adjusted p-values were 0.00007139 on validation and 0.03414 on replication. This was the only one of ten primary comparisons to pass in each sample.

The fixed model gained 0.667 and 0.812 IoU percentage points over the detector. The adjusted precision bounds crossed zero, so the results do not establish simultaneous superiority over the detector on all three metrics. The single expert was within 0.009 IoU points in both samples. These measures describe localization on matched cars. They do not measure detection AP or discovery of missed objects.

## Inspect the implementation

| Area | Source |
| --- | --- |
| Detector features and image sampling | [Array API](lild/api.py), [candidate features](lild/features13.py), [boundary strips](lild/patch.py) |
| Joint coverage and ten LI v1.5 policies | [LI Raw](lild/raw.py), [risk allocation](lild/li15.py) |
| Joint boundary prediction and transfer | [LD v1.2 network](lild/net12.py), [domain mapping](lild/adapter.py) |
| Ten proposed LD actions and ten controls | [Decision heads](lild/policy.py), [C++ solver](lild/policy.cpp) |
| Experiments and statistics | [Policy registry](results/policies.csv), [summary values](results/summary.csv), [paired tests](lild/statistics.py) |

Run `python verify.py` with the standard library to verify the bundled evidence. With dependencies installed, `python -m unittest discover -v` checks geometry, optimization and synthetic learning. Set `LILD_WEIGHTS` to the full ZIP to include all exported models.

The repository contains the supplied-input refinement pipeline. Reconstructing all 66 historical LI inputs requires additional upstream models and data. See [reproduction scope](docs/weights.md), [array conventions](docs/method.md), [version notes](RELEASE_NOTES.md) and [citation metadata](CITATION.cff).
