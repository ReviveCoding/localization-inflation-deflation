"""Run the LI solver and all LD actions on simulated boxes."""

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
    # Generate separate scenarios for the search limit and the boundary estimate.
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
    print("Synthetic 320 x 200 image. Coordinates are left, top, right, bottom in pixels.")
    print("Detector box            ", row["baseline"])
    print("LI Raw search region    ", search.round(2).tolist())
    print("Refined box             ", boxes[6].round(2).tolist())
    print("Scenarios covered       ", f"{covered}/100")
    print("Actions evaluated       ", len(boxes), "(10 proposals, 10 controls)")
    print("This example uses simulated boundaries and default decision rules.")


if __name__ == "__main__":
    main()
