# Localization Inflation and Deflation v0.2.0

A pretrained bounding-box refiner for car detections. The model estimates where an object ends, then decides whether each boundary is worth moving. You can change the search region or decision policy while keeping the detector and fitted boundary network fixed.

## Run it

Download [starter weights](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-starter-v0.2.0.zip) to the repository root. Use Python 3.11 or 3.12 and a C++17 compiler with OpenMP.

```sh
python -m pip install -r requirements-learning.txt
python -m lild.infer lild-starter-v0.2.0.zip
```

The command runs the trained five-member ensemble on a synthetic example. [Bring your own detections](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.0/docs/weights.md) or [read the design](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.0/docs/design.md).

## Study highlights

- More high-overlap boxes. On 1,196 matched Open Images validation cars, the fixed robust model raised mean IoU from 85.801% to 86.468%. The number of cars reaching IoU ≥ 0.95 rose from 194 to 287. In a separate exploratory replication with 319 cars, the count rose from 59 to 86.
- Fewer large losses when calibrating decisions. Holding the outer region fixed, the calibrated policy reduced the count of IoU losses above two percentage points from 106 to 14 and from 30 to 3. Large improvements also became less frequent.
- Target-specific fitting improved region recall, region precision and IoU over transfer after Holm correction in both samples. The adjusted experiment did not establish simultaneous superiority over the original detector on all three metrics.

[Evaluation and tradeoffs](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.0/docs/evaluation.md) · [Stored measurements](https://github.com/ReviveCoding/localization-inflation-deflation/blob/v0.2.0/results/summary.csv)

## Assets

| File | Contents |
| --- | --- |
| `lild-starter-v0.2.0.zip` | Five visual LD models with fitted decisions, 2.1 MB |
| `lild-weights-v0.2.0.zip` | All 80 models, including the starter set, 320 decision heads and LI calibration for two detectors, 25.7 MB |
| `lild-results-v0.2.0.zip` | 55 aggregate analysis tables, registered comparisons and an offline verifier, 5.7 MB |
| `localization-inflation-deflation-v0.2.0.zip` | Tested source snapshot with inference examples and documentation |
| `SHA256SUMS.txt` | Digests of the four packaged ZIPs |

The source and ZIP assets use distribution version 0.2.0. Research versions remain LI v1.5 and LD v1.2. Weight files contain numeric arrays with no serialized Python objects. The original detector, individual training neighbors, images, annotations, and raw predictions are excluded. The package accepts saved detections and user-supplied search rectangles or expansion scenarios.
