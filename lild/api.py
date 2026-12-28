"""Encode detections and convert between pixel coordinates and signed offsets."""

from types import SimpleNamespace

import numpy as np

from . import adapter, features13, policy


def encode(records):
    """Encode associated XYXY proposals in decreasing order of confidence.

    Each record supplies image_wh, baseline, score and candidates.
    The negative control uses the record ID to shuffle confidence scores.
    """
    x, boxes, slots = [], [], []
    for i, item in enumerate(records):
        wh = np.asarray(item["image_wh"], dtype=float)
        box = np.asarray(item["baseline"], dtype=float)
        score = float(item["score"])
        rows = np.asarray(item["candidates"], dtype=float)
        if rows.shape == (0,):
            rows = np.empty((0, 5))
        if wh.shape != (2,) or box.shape != (4,) or not 0 < score <= 1:
            raise ValueError("Invalid frame, baseline or detector score")
        if rows.ndim != 2 or rows.shape[1] != 5 or len(rows) > 32:
            raise ValueError("Supply up to 32 rows of [left,top,right,bottom,confidence]")
        all_boxes = np.vstack([box, rows[:, :4]])
        if not (
            np.isfinite(wh).all()
            and np.isfinite(all_boxes).all()
            and (all_boxes[:, :2] >= 0).all()
            and (all_boxes[:, 2:] <= wh).all()
            and (all_boxes[:, 2:] > all_boxes[:, :2]).all()
        ):
            raise ValueError("All boxes must have positive area inside the frame")
        scores = rows[:, 4]
        if not ((scores > 0).all() and (np.diff(np.r_[score, scores]) <= 0).all()):
            raise ValueError("Scores must be positive and ordered, with the anchor first")
        x.append(
            features13.features(
                dict(image_wh=wh, baseline=box, candidates=rows, score=score, id=item.get("id", i))
            )
        )
        boxes.append(box)
        w, h = box[2:] - box[:2]
        slot = np.zeros((32, 5), dtype=np.float32)
        slot[: len(rows), :4] = (rows[:, :4] - box) / [-w, -h, w, h]
        slot[: len(rows), 4] = scores
        slots.append(slot)
    if not x:
        raise ValueError("At least one anchor is required")
    X = np.stack(x)
    return SimpleNamespace(X=X, b=np.stack(boxes), L=X[:, 7:11].copy(), C=np.stack(slots))


def decode(anchor, offsets):
    """Convert outward offsets with shape (N,...,4) into XYXY coordinates."""
    b, d = np.asarray(anchor, dtype=float), np.asarray(offsets, dtype=float)
    if b.ndim != 2 or b.shape[1] != 4 or d.ndim < 2 or d.shape[0] != len(b) or d.shape[-1] != 4:
        raise ValueError("Inconsistent anchor and offset shapes")
    wh = b[:, 2:] - b[:, :2]
    if (wh <= 0).any() or not (np.isfinite(b).all() and np.isfinite(d).all()):
        raise ValueError("Invalid box")
    size = (len(b),) + (1,) * (d.ndim - 2) + (4,)
    return b.reshape(size) + d * np.column_stack([-wh, wh]).reshape(size)


def refine(batch, caps, draws, aux, *, tier=4, learned=None, knobs=None):
    """Evaluate all 20 actions for each supplied LI cap, with 128 LD draws.

    Call separately for each seed before averaging the returned offsets.
    Missing learned heads use the policy engine's untrained defaults.
    """
    y = np.asarray(draws, dtype=float)
    a = np.asarray(caps, dtype=float)
    n = len(batch.b)
    if a.ndim == 2:
        a = a[:, None, :]
    if a.ndim != 3 or a.shape[1] == 0 or a.shape[0] != n or a.shape[2] != 4:
        raise ValueError("Expected one or more search regions per detection with shape (N, K, 4)")
    if not np.isfinite(a).all() or (a < 0).any() or (a > batch.L[:, None] + 1e-8).any():
        raise ValueError("Search limits must lie between the anchor and the image boundary")
    if tier not in (1, 2, 3, 4) or y.shape != (n, 128, 4) or not np.isfinite(y).all():
        raise ValueError("Expected 128 finite joint draws per anchor and a tier from 1 to 4")
    if (y > batch.L[:, None] + 1e-8).any():
        raise ValueError("A draw extends past the image")
    if np.shape(aux["expert_dispersion"]) != (n, 4):
        raise ValueError("Expert dispersion must be N by 4")
    args = adapter.inputs(batch, np.arange(n), tier, y, aux, learned)
    return policy.predict(y, a, *args, knobs=knobs)


def registered_outputs(d, names):
    """Return the 660 LI/LD combinations and the ten ConstrainedJoint controls.

    Caps must be in the order specified by results/policies.csv.
    """
    d = np.asarray(d)
    names = list(names)
    if d.ndim != 4 or d.shape[1:] != (66, 20, 4) or len(names) != 66 or len(set(names)) != 66:
        raise ValueError("Expected 66 distinct LI methods and 20 LD outputs")
    if names != sorted(names) or "ConstrainedJoint" not in names:
        raise ValueError("Expected canonical input order and ConstrainedJoint")
    return np.concatenate(
        [d[:, :, :10].reshape(len(d), 660, 4), d[:, names.index("ConstrainedJoint"), 10:]], axis=1
    )
