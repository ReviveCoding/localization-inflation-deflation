# Model and array interfaces

For a first prediction with fitted weights, follow the [pretrained guide](weights.md). For the mathematical objectives, see [design](design.md).

## From a detector to a local coordinate frame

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

Supply up to 32 associated candidates per anchor in non-increasing confidence order. The caller chooses the candidates. The encoder checks validity and ordering, then computes 84 geometry and confidence features. It does not perform detection, non-maximum suppression or object association. The internal candidate matrix holds four offsets and a score. Zero score denotes padding.

## Inflation

LI Raw minimizes the increase in normalized rectangle area, (1+l+r)(1+t+b) − 1, over nonnegative offsets covering at least 95 of 100 joint expansion scenarios. At most five distinct rows may fail across the four edges. Consequently, one of the six largest observed coordinates per edge suffices for a minimum. The solver forms the union of failing rows across all four sides before checking coverage. The exact minimum applies to this finite scenario problem. It gives no population coverage guarantee.

Use `raw_direction(scenarios, frame)` in [raw.py](../lild/raw.py) on N × 100 × 4 in-frame expansion samples. This yields the unscaled direction. The archived L4 results also used the study's calibration stage. The released demo supplies its own scenarios.

The ten additional LI v1.5 policies in [li15.py](../lild/li15.py) take four levels of three precomputed baseline regions, CompetitiveJoint, TreeRank and LIrank. For each level the data are a dictionary of N × 4 arrays. The four target pairs for full capture and region recall are (90%, 99%), (95%, 99.5%), (97%, 99.7%) and (99%, 99.9%). Measured coverage by method is available in the study tables.

Call `li15.fit(X, Y, L, raw, groups)` only on calibration data. Fit and price selection use disjoint groups when group IDs are supplied. For new data, call `li15.predict(state, X, L, raw, level)` with the new features and baseline regions. The return value maps ten method names to arrays. The [numerical tests](../tests/test_core.py) illustrate the contract with synthetic reference regions.

## Deflation

The boundary model observes the anchor, candidate signals and optional image strips. It predicts a distribution for all four edges before the policy applies a particular LI constraint. The LD search enforces the interval from −0.49 to the allowed outward displacement per edge. This lets the model shrink an already loose anchor.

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

Use [patch.py](../lild/patch.py) with a BGR array for visual input. The group and sample identifiers required by the training routines can remain local. For tier 4 training, provide candidate association labels when available. Mark the ground truth complete only when the competing objects from each frame have been included.

[net12.py](../lild/net12.py) exposes fit, calibrate and draws. Its objective includes a joint energy score, bias residuals, edge quality and, where present, visual and association losses. The transfer functions in [adapter.py](../lild/adapter.py) estimate adjustments in center and log-size space on separate target-side groups. Both routes in the reported study use target supervision.

[policy.py](../lild/policy.py) fits decision heads using out-of-fold draws. The gain, mixture and joint decision heads use separate groups. Supply learned heads and development-selected knobs to reproduce the corresponding policy on your inputs. The optional [integration test](../tests/test_learning.py) demonstrates CPU fitting on synthetic data, with disjoint indices for fitting, calibration and evaluation.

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

The ten controls include a single expert, whole-box selection, coordinate mean, edge median, direct regression, residual correction, translation, shape change, uncalibrated search and a risk-neutral decision. Use [policies.csv](../results/policies.csv) for their exact order.

In the registered layout, 66 LI inputs each supply the first ten outputs. The ten controls are counted once under ConstrainedJoint. The array adapter therefore maps 1,320 potential actions to 670 registered rows. Average displacements across the five seeds before calculating the ensemble metrics.

## Reproduction boundary

The public array adapters replace the original filesystem dependencies. The weight archives include the fitted boundary networks, policy heads, transport maps and LI v1.5 calibration tables. Repeating the detector study also requires the original data partitions, detector outputs, legacy reference regions and the LI Raw neighborhood store. The public demos generate their own inputs. No files are fetched on import or by the tests.
