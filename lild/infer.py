"""Refine saved detections. Omit --input to run the synthetic example."""

import argparse
import json
from pathlib import Path

import numpy as np

from .api import decode, encode
from .pretrained import ACTIONS, SEEDS, Weights, search_caps


def example():
    """Generate one image and 100 correlated expansion scenarios."""
    image = np.full((200, 320, 3), (194, 182, 174), dtype=np.uint8)
    image[64:153, 75:234] = (95, 87, 30)
    image[75:102, 89:213] = (228, 208, 178)
    rng = np.random.default_rng(812)
    noise = rng.normal(0, 0.02, size=(100, 4))
    shared = rng.uniform(0, 0.08, size=(100, 1))
    scenarios = np.maximum(0, [0.04, 0.01, 0.03, 0.02] + shared + noise)
    rows = [
        dict(
            image_wh=[320, 200],
            baseline=[80, 61, 230, 151],
            score=0.92,
            candidates=[[73, 68, 224, 155, 0.64], [76, 63, 233, 154, 0.52]],
            scenarios=scenarios.tolist(),
        )
    ]
    return image, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Path to the starter or complete weight ZIP")
    parser.add_argument("--input", type=Path, help="JSON file containing detections for one image")
    parser.add_argument("--image", type=Path, help="Image file for visual inference")
    parser.add_argument(
        "--tier",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Feature tier, from anchor geometry (1) to learned candidate features (4, default)",
    )
    parser.add_argument(
        "--route",
        choices=("D", "T"),
        default="D",
        help="Target training (D, default) or transfer with target adaptation (T)",
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Use the model trained without image strips. Requires the complete ZIP.",
    )
    parser.add_argument(
        "--action",
        choices=ACTIONS,
        default="robust",
        help="Boundary decision rule (default: robust)",
    )
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="Run one seed instead of the five-model ensemble"
    )
    parser.add_argument(
        "--device", default="cpu", choices=("cpu", "cuda"), help="PyTorch device (default: cpu)"
    )
    args = parser.parse_args()
    if args.input is None:
        if args.image:
            parser.error("--image requires --input with detections")
        image, rows = example()
    else:
        rows = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            parser.error("Expected a nonempty JSON array of records")
        image = None
        if args.no_visual and args.image:
            parser.error("Omit --image with --no-visual")
        if not args.no_visual:
            if not args.image:
                parser.error("Visual inference requires --image")
            import cv2

            image = cv2.imdecode(
                np.frombuffer(args.image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None:
                parser.error("Could not decode the supplied image")
    weights = Weights(args.weights)
    seeds = SEEDS if args.seed is None else (args.seed,)
    result = weights.refine(
        rows,
        image,
        route=args.route,
        tier=args.tier,
        visual=not args.no_visual,
        seeds=seeds,
        device=args.device,
        action=args.action,
    )
    batch = encode(rows)
    outer = decode(batch.b, search_caps(rows, batch))
    print(
        json.dumps(
            dict(
                synthetic=args.input is None,
                route=args.route,
                tier=args.tier,
                visual=not args.no_visual,
                action=args.action,
                seeds=seeds,
                anchor_xyxy=batch.b.tolist(),
                search_xyxy=outer.tolist(),
                refined_xyxy=result.tolist(),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
