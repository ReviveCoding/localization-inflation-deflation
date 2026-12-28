"""Synthetic geometry only. No image, training data or model file is loaded."""

import numpy as np

from .api import encode, decode, refine
from .raw import raw_direction


def example():
    row = dict(
        id="example",
        image_wh=[320, 200],
        baseline=[80, 61, 230, 151],
        score=0.92,
        candidates=[[73, 68, 224, 155, 0.64], [76, 63, 233, 154, 0.52], [74, 62, 238, 152, 0.37]],
    )
    batch = encode([row])
    rng = np.random.default_rng(812)
    # Synthetic joint scenarios demonstrate the interfaces at each stage.
    li = np.clip(rng.normal([0.12, 0.04, 0.095, 0.07], 0.043, (1, 100, 4)), 0, batch.L[:, None])
    cap = raw_direction(li, batch.L)
    y = np.minimum(rng.normal([0.07, -0.035, 0.025, 0.03], 0.018, (1, 128, 4)), batch.L[:, None])
    aux = {
        "expert_dispersion": y.std(axis=1),
        "peaks": np.quantile(y, [0.40, 0.65], axis=1).transpose(1, 0, 2),
    }
    result = refine(batch, cap, y, aux)
    return (
        row,
        decode(batch.b, cap)[0],
        decode(batch.b, result)[0, 0],
        int((li <= cap[:, None]).all(2).sum()),
    )


def main():
    row, search, boxes, covered = example()
    print("Synthetic example | 320 x 200 | XYXY pixels")
    print("Original anchor         ", row["baseline"])
    print("LI Raw search region    ", search.round(2).tolist())
    print("LD robust decision      ", boxes[6].round(2).tolist())
    print("Covered LI scenarios    ", f"{covered}/100")
    print("LD outputs              ", len(boxes), "(10 proposals, 10 controls)")
    print("Synthetic draws and default heads only. See results/ for the archived study.")


if __name__ == "__main__":
    main()
