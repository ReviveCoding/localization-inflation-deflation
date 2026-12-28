# Pretrained models

Both downloads work offline once you have installed the dependencies. Use the original ZIP directly. The loader reads numerical arrays with `allow_pickle=False`, checks the ZIP against [digests in the source tree](../lild/assets.json) and verifies each selected member. It never extracts a checkpoint into the working tree.

| Download | Contents | Recommended use |
| --- | --- | --- |
| [Starter, 2.1 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-starter-v0.2.0.zip) | Five target-trained visual T4 networks with their fitted policies | Refine user-supplied detections with the main LD ensemble |
| [Complete, 25.7 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-weights-v0.2.0.zip) | All 80 LD networks, 320 policy heads and two sets of LI calibration tables | Compare input tiers, target training, transfer, visual input and LI policies |

The complete archive includes the starter models. Choose one archive. These are box refiners trained for car localization with YOLOv5s inputs in the Open Images study. You supply a detector or saved boxes. The separate s and m LI calibrations correspond to YOLOv5s and YOLOv5m. There is no claim that the LD networks generalize to new classes, cameras or detectors without evaluation.

## Five decisions per prediction

Each network produces a joint distribution over four boundaries. For each of the five training seeds, LD draws 128 scenarios and evaluates the requested action. The final coordinates are the mean of the five decisions. Averaging network weights or scores would change the decision rule. For debugging, `--seed 1501` runs only one member.

Each LD member stores its network tensors, normalization, temperature, four learned heads for gain, direct correction, mixture and joint choice, and three discrete decision settings. Transfer models also carry a size and frame-conditioned transformation. Models share the action engine, so ten proposed LD policies and ten controls do not require twenty separate network downloads.

| Axis | Values | Meaning |
| --- | --- | --- |
| Route | D, T | Target-specific training or source training with target-side adaptation. Both use target labels. |
| Feature tier | 1 | Anchor and frame geometry plus confidence |
| | 2 | Adds summary statistics of retained candidates |
| | 3 | Adds joint geometry and confidence dependence |
| | 4 | Adds an explicit candidate encoder and association estimates |
| Image | Off, on | Optional strips sampled at two scales for each edge |
| Seed | 1501 through 1505 | Independently fitted members |

The full grid has 2 × 4 × 2 × 5 = 80 members. The frozen independent comparison used visual tier 4. Only the target-trained and transfer models at that setting were used for the primary comparison. The grid also includes feature ablations and supporting fits. The 25 development conditions used condition-specific training splits. These archives contain the final Open Images study models. Cross-validation fits are omitted.

## Run on your detections

Use Python 3.11 or 3.12, PyTorch, NumPy, OpenCV and a C++17 compiler with OpenMP. The first inference builds the native solver. On Windows, open an x64 Visual Studio Developer Command Prompt. On Linux, install g++ and its OpenMP runtime.

```sh
python -m pip install -r requirements-learning.txt
python -m lild.infer lild-starter-v0.2.0.zip
```

With no input file, the command constructs a synthetic image and 100 artificial expansion scenarios, solves the LI Raw coverage problem and applies the trained LD ensemble. The result includes the original, search and final box in pixel coordinates. The example illustrates the interface. Its search scenarios differ from the study's learned and calibrated LI inputs.

For a real photograph, make a JSON array in the format of [detections.json](../examples/detections.json). Use coordinates from your image. Each entry describes one object in the same frame.

```sh
python -m lild.infer lild-starter-v0.2.0.zip --image car.jpg --input detections.json
python -m lild.infer lild-weights-v0.2.0.zip --input detections.json --no-visual --route T --action calibrated
```

Use absolute XYXY pixels for `baseline` and `search`. Supply strictly positive confidence scores in non-increasing order, with the original detection first. Associate the candidates with the same object upstream. The candidate array may be empty and holds at most 32 rows. The search rectangle must include the anchor and fit inside the frame. Alternatively, supply `scenarios` as 100 joint vectors in nonnegative anchor units, in left, top, right, bottom order. Supply one of these two fields per record.

The example JSON uses a synthetic 320 × 200 frame. You can run it without a photograph using the second command and `--input examples/detections.json`. The default device is CPU. CUDA is optional. Apply the same sample preprocessing and evaluate on your own data before using a new detector.

## Array API

```python
import json
from pathlib import Path
from lild.pretrained import Weights

rows = json.loads(Path("examples/detections.json").read_text())
model = Weights("lild-weights-v0.2.0.zip")
boxes = model.refine(rows, visual=False, route="T", action="calibrated")
```

For a single image with multiple detections, pass the list and the uint8 BGR array together. For precomputed patches and multiple search regions, `model.predict(batch, caps)` yields signed offsets of shape N × K × 20 × 4. See [the coordinate and policy guide](method.md) and the [ordered action names](../lild/pretrained.py). All controls in the registered experiment used the Constrained Joint cap.

## LI calibration and reproducibility

The full archive includes detector-specific aggregate risk tables, quantile cut points and selected prices for all four levels. For the ten LI v1.5 methods, pass the three earlier reference regions for the requested level.

```python
from lild import li15
from lild.api import encode

def inflation_regions(model, rows, competitive_joint, tree_rank, li_rank):
    batch = encode(rows)
    references = {4: {"CompetitiveJoint": competitive_joint,
                       "TreeRank": tree_rank, "LIrank": li_rank}}
    return li15.predict(model.inflation("s"), batch.X, batch.L, references, 4)
```

Each input region has shape N × 4 in nonnegative anchor units. The LI Raw solver is a separate path. The original scenario generator refers to individual training neighbors and residuals. The release omits that store, detector weights, annotations, raw images, model training histories and fold predictions. To reproduce the study's LD output for a specific input you need its calibrated L4 search region, associated candidates and image strips. The public ZIP alone cannot reconstruct the original detector-to-L4 pipeline.

## Export checks

- All 80 LD exports matched the original checkpoint predictions exactly on three synthetic anchors, three alternative regions and 20 actions per anchor. This covers 14,400 box outputs. Both detector-specific LI exports matched all 240 synthetic outputs across ten policies and four levels.
- A separate CPU check on Windows used the first 12 matched cars from each stored sample, with the original patches and caps. The largest absolute difference from archived robust LD offsets was 2.29 × 10⁻⁸ in validation and 1.124 × 10⁻⁷ in replication, in units of anchor width or height. The check covered both routes with visual T4, nonvisual T4 and visual T1. The s-calibrated LI outputs agreed exactly using the three original reference regions.
- These checks verify export fidelity on the stated inputs. They do not estimate accuracy. For accuracy and uncertainty, see [evaluation](evaluation.md).

To exercise every model locally, set `LILD_WEIGHTS` to the path of the complete ZIP and run `python -m unittest discover -v`. The starter ZIP runs the ensemble checks and skips the full-grid tests.
