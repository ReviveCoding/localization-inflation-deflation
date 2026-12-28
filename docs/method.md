# Array reference

[Pretrained inference](weights.md) uses the same arrays as the [LI and LD solvers](design.md). The first dimension always indexes detections.

## Coordinates

An anchor is a scored detection with positive width w and height h in absolute XYXY pixels. For outward offsets (l, t, r, b), the updated box is (x₀ − wl, y₀ − ht, x₁ + wr, y₁ + hb). Positive coordinates expand an edge. Negative coordinates move it inward.

```python
from lild.api import encode, decode

batch = encode([{
    "image_wh": [320, 200],
    "baseline": [80, 61, 230, 151],
    "score": 0.92,
    "candidates": [[73, 68, 224, 155, 0.64], [76, 63, 233, 154, 0.52]],
}])
frame_xyxy = decode(batch.b, batch.L)
```

Associate up to 32 proposals with each detection and sort them by decreasing confidence. The encoder checks the coordinates and scores, then computes 84 features. Each row of `batch.C` holds four signed offsets and a confidence score. Zero confidence marks padding.

For example, moving the left edge of a 150-pixel-wide box from 80 to 65 gives $l=(80-65)/150=0.10$. With $l=-0.10$ the edge moves inward to 95. Passing `batch.L` to `decode` recovers the entire image rectangle.

## Array shapes

Here $N$ is the number of detections and $K$ is the number of search regions per detection.

| Field | Shape | Interpretation |
| --- | --- | --- |
| b | N × 4 | Original anchor in XYXY pixels |
| L | N × 4 | Outward distance to each frame boundary |
| X | N × 84 | Original geometry and candidate statistics |
| C | N × 32 × 5 | Candidate offsets and score |
| patch | N × 4 × 2 × 40 × 80 × 3 | Optional uint8 BGR strips at two scales per edge |
| y | N × 4 | Signed target displacements, fitting or calibration only |
| draws | N × 128 × 4 | Joint LD boundary scenarios for one seed |
| caps | N × K × 4 | Nonnegative LI constraints in anchor units |
| decisions | N × K × 20 × 4 | Ten proposed actions followed by ten controls |

## Fitting and inference

[LI Raw](../lild/raw.py) takes `raw_direction(scenarios, frame)` with shapes `(N, 100, 4)` and `(N, 4)`. Each scenario must lie between the anchor and the image boundary. The result is the minimum-area expansion before calibration.

The [ten LI v1.5 policies](../lild/li15.py) use three reference regions at each calibration level. Supply `raw[level]` with keys `CompetitiveJoint`, `TreeRank` and `LIrank`. Each value has shape `(N, 4)`.

| Level | Target full capture | Target region recall |
| --- | ---: | ---: |
| L1 | 90% | 99% |
| L2 | 95% | 99.5% |
| L3 | 97% | 99.7% |
| L4 | 99% | 99.9% |

Use `li15.fit(X, Y, L, raw, groups)` on calibration data. Group IDs keep risk estimation and price selection on separate groups. For inference, `li15.predict(state, X, L, raw, level)` returns a dictionary of ten expansion arrays. The [unit tests](../tests/test_core.py) show how to build the inputs.

The [LD network](../lild/net12.py) exposes `fit`, `calibrate` and `draws`. For visual input, sample [boundary strips](../lild/patch.py) from a BGR image. Training combines a joint energy score with losses for bias, edge quality and, where available, visual and association targets. For tier 4, provide candidate association labels when available. Set `complete_gt=True` only if all competing objects in the frame are annotated.

The [transfer model](../lild/adapter.py) estimates the shift in center and log size on separate target groups. Both training routes in the study use target labels. The [decision heads](../lild/policy.py) use out-of-fold draws and separate groups for gain estimation, expert mixing and joint selection. The [CPU training test](../tests/test_learning.py) illustrates these splits.

## LD action order

The first ten entries along the action axis correspond to the following rules. Use their zero-based positions when indexing the array.

| Action | What changes |
| --- | --- |
| Directional recombination | Select one expert coordinate per edge |
| Bidirectional recombination | Include reflected displacements in the search |
| Marginal occupancy | Screen rectangles by their expected overlap |
| Area exchange | Move and reshape the box at constant area |
| Adaptive area exchange | Allow scale changes as well as shape changes |
| Calibrated gain | Correct predicted gains using out-of-fold residuals |
| Distributionally robust | Give weight to the lower tail of scenario gains |
| Directional mixture of experts | Learn separate expert weights for each edge |
| Sequential boundary | Compare individual moves with stopping |
| Joint risk-constrained Pareto | Choose among competing proposals using a calibrated tradeoff |

Entries 10 through 19 are the single expert, whole-box gate, coordinate mean, edge median, direct regression, residual correction, translation, shape change, uncalibrated search and risk-neutral decision. The [registry](../results/policies.csv) gives the corresponding study identifiers.

For each of the 66 search regions, `api.registered_outputs` keeps the first ten actions. It adds the ten controls once under `ConstrainedJoint`, giving 670 rows per detection. Average the five sets of offsets before computing ensemble metrics. See the [model archive guide](weights.md#li-calibration) for the inputs needed to reproduce a study prediction.
