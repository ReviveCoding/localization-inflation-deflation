# Pretrained models

The LD models refine car detections. The Open Images experiments used boxes from YOLOv5s. The LI calibration tables cover both YOLOv5s and YOLOv5m.

| Archive | Models | Use |
| --- | --- | --- |
| [Starter, 2.1 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-starter-v0.2.1.zip) | Five target-trained visual models, tier 4 | Default ensemble for images and saved detections |
| [Complete, 25.7 MB](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-weights-v0.2.1.zip) | All 80 LD models and both LI calibration sets | Feature ablations, transfer, inference without images and LI calibration |

The complete archive includes the starter models. Keep the ZIP intact. The loader checks its SHA-256 digest against [assets.json](../lild/assets.json), verifies each requested member and reads NumPy arrays with `allow_pickle=False`. The v0.2.0 weight archives have the same contents and still work.

## Installation

Use Python 3.11 or 3.12. The first prediction compiles the C++17 solver with OpenMP. On Linux, use g++. On Windows, use an x64 Visual Studio Developer Command Prompt. Run these commands from the repository root with the starter ZIP in the same directory.

```sh
python -m pip install -r requirements-learning.txt
python -m lild.infer lild-starter-v0.2.1.zip
```

With no input file, the example generates an image, an anchor and 100 correlated expansion scenarios. LI Raw fits the search region to those scenarios. The five trained LD models then refine the anchor. The example needs no additional data or GPU.

## Input format

Prepare one JSON file per image. Each entry describes one detection and any lower-scoring proposals that belong to the same object. See [detections.json](../examples/detections.json) for a 320 × 200 example.

| Field | Format |
| --- | --- |
| `image_wh` | Width and height in pixels, in that order |
| `baseline` | Detector box as `[left, top, right, bottom]` in pixels |
| `score` | Detector confidence in (0, 1] |
| `candidates` | Up to 32 rows of `[left, top, right, bottom, score]`, highest confidence first. Use `[]` if none are available. |
| `search` | Outer rectangle in pixels. It must contain the detector box and stay inside the image. |
| `scenarios` | Alternative to `search`. Supply 100 joint expansion vectors in [anchor units](method.md). |

Include exactly one of `search` and `scenarios` per detection. No candidate may have a higher confidence score than the anchor. The program expects associated proposals, so keep detections of neighboring objects in separate records.

For an image and its detections, run

```sh
python -m lild.infer lild-starter-v0.2.1.zip --image car.jpg --input detections.json
```

The output fields `anchor_xyxy`, `search_xyxy` and `refined_xyxy` contain pixel coordinates in input order. The default is CPU inference. Use `--device cuda` with a CUDA-enabled installation of PyTorch.

The complete ZIP also supports inference from boxes alone. This example uses the supplied JSON file and the calibrated gain rule.

```sh
python -m lild.infer lild-weights-v0.2.1.zip --input examples/detections.json --no-visual --route T --action calibrated
```

## Python API

```python
import json
from pathlib import Path

from lild.pretrained import Weights

records = json.loads(Path("examples/detections.json").read_text())
model = Weights("lild-weights-v0.2.1.zip")
boxes = model.refine(records, visual=False, route="T", action="calibrated")
```

For visual inference, pass an OpenCV image as the second argument to `model.refine(records, image)`. For precomputed image strips and multiple search regions, `model.predict(batch, caps)` returns offsets with shape `(N, K, 20, 4)`. The [array reference](method.md) lists the dimensions and action order.

## Model selection

| Option | Values | Input or training method |
| --- | --- | --- |
| `--route` | D | Train on the target dataset |
| | T | Train on the source dataset, then adapt to labeled target data |
| `--tier` | 1 | Anchor geometry, frame boundaries and confidence |
| | 2 | Tier 1 plus candidate summary statistics |
| | 3 | Tier 2 plus joint geometry and the relationship between confidence and position |
| | 4 | Tier 3 plus a learned candidate encoder and association scores |
| `--no-visual` | Omitted by default | Select the model trained without image strips |
| `--seed` | 1501 to 1505 | Run one fitted member. Omit to average all five predictions. |

Each network draws 128 joint boundary scenarios and evaluates the requested action. The ensemble averages the resulting box coordinates. The 80 networks span two training routes, four feature tiers, two image settings and five seeds. The prespecified comparison used visual tier 4 on both routes.

Each network comes with normalization parameters, a temperature, four fitted decision heads and three settings for expert and policy selection. Transfer models also include a transformation conditional on object size and proximity to the frame. The same network supports ten proposed actions and ten controls.

## LI calibration

The complete archive stores quantile cut points, aggregate risk tables and fitted prices at four coverage levels. The ten LI v1.5 policies take three reference regions as inputs. Each region is an N × 4 array of outward offsets. This example applies the YOLOv5s calibration at level 4.

```python
from lild import li15
from lild.api import encode

def inflation_regions(model, records, competitive_joint, tree_rank, li_rank):
    batch = encode(records)
    regions = {4: {
        "CompetitiveJoint": competitive_joint,
        "TreeRank": tree_rank,
        "LIrank": li_rank,
    }}
    return li15.predict(model.inflation("s"), batch.X, batch.L, regions, 4)
```

LI Raw takes a different input. Its original scenario generator uses individual training examples and their residuals. The public solver accepts precomputed scenarios. To reproduce a particular LD prediction from the study, supply the original calibrated search region, detection, candidates and image strips.

The archives omit detector weights, training examples, images, annotations, cross-validation fits and individual predictions. The development experiments used separate training splits for each condition.

## Export verification

The export test compared each network with its original checkpoint on three synthetic anchors, three search regions and 20 actions. All 14,400 predicted boxes matched exactly. Both LI calibration sets also matched the original 240 outputs across four levels and ten policies.

A Windows CPU check used the first 12 matched cars from each stored sample. It covered both training routes with visual tier 4, nonvisual tier 4 and visual tier 1. The largest absolute differences from the archived robust LD offsets were 2.29 × 10⁻⁸ on validation and 1.124 × 10⁻⁷ on replication, in units of anchor width or height. The YOLOv5s LI outputs matched exactly with the original reference regions.

To run the public tests with all models on Linux, use

```sh
LILD_WEIGHTS=lild-weights-v0.2.1.zip python -m unittest discover -v
```

In a Windows Developer Command Prompt, use

```bat
set LILD_WEIGHTS=lild-weights-v0.2.1.zip
python -m unittest discover -v
```

The [evaluation](evaluation.md) reports localization accuracy. The tests above check whether the exported models reproduce their original predictions.
