# Localization Inflation and Deflation v0.2.1

This patch updates the documentation, figure labels, command-line help and code comments for LI v1.5 and LD v1.2. It also documents how many boxes crossed the 0.95 IoU threshold in each direction. The inference code, trained parameters and experiment results are unchanged. Both weight archives are byte-for-byte identical to v0.2.0.

## Files

| Download | Contents |
| --- | --- |
| [Starter weights](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-starter-v0.2.1.zip) | Five visual models for car detections, 2.1 MB |
| [Complete weights](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-weights-v0.2.1.zip) | All 80 LD models, 320 decision heads and two LI calibration sets, 25.7 MB |
| [Results](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-results-v0.2.1.zip) | 55 analysis tables and an offline verification script, 5.7 MB |
| [Source](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/localization-inflation-deflation-v0.2.1.zip) | Python and C++ code, examples, documentation and tests |
| [SHA256SUMS.txt](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/SHA256SUMS.txt) | Checksums for the four ZIP files above |

## First run

Extract the source, place the starter ZIP in the repository root and leave it compressed. The example requires Python 3.11 or 3.12 and a C++17 compiler with OpenMP.

```sh
python -m pip install -r requirements-learning.txt
python -m lild.infer lild-starter-v0.2.1.zip
```

The example runs the trained ensemble on a synthetic image. For real images, supply your own detections, associated proposals and search limits. The detector and the individual training records used to generate the original search regions are outside this distribution.

[Input format](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.1/docs/weights.md#input-format) · [Method](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.1/docs/design.md) · [Evaluation on Open Images](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.1/docs/evaluation.md)
