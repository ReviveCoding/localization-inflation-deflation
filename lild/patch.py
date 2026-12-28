"""Sample two BGR strips per side of an anchor, in L,T,R,B order."""

import numpy as np


def boundary_patch(im, box, score):
    import cv2

    box = np.asarray(box, dtype=np.float64)
    if im.ndim != 3 or im.shape[-1] != 3 or im.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 BGR image")
    if box.shape != (4,) or not np.isfinite(box).all() or not 0 <= score <= 1:
        raise ValueError("Invalid XYXY anchor or score")
    wh = box[2:] - box[:2]
    if (wh <= 0).any() or (box[:2] < 0).any() or (box[2:] > im.shape[1::-1]).any():
        raise ValueError("Expected a positive-area anchor within the frame")
    limits = np.r_[box[:2] / wh, (np.array(im.shape[1::-1]) - box[2:]) / wh]
    Z = (np.arange(40, dtype="f") + 0.5 - 20) / 10
    T = (np.arange(80, dtype="f") + 0.5) / 80
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    assert abs([w, h] * (1 + limits[:2] + limits[2:]) - np.array(im.shape[:2][::-1])).max() < 0.05
    g = 0.01 + 0.025 * (1 - score)
    a = np.outer([1, 2], Z).ravel() * (g * w + 1.5)
    b = np.outer([1, 2], Z).ravel() * (g * h + 1.5)
    x = x0 + T * w
    y = y0 + T * h
    xx = np.stack(
        [
            (x0 - a)[:, None] + 0 * y,
            x + 0 * b[:, None],
            (x1 + a)[:, None] + 0 * y,
            x + 0 * b[:, None],
        ]
    )
    yy = np.stack(
        [
            y + 0 * a[:, None],
            (y0 - b)[:, None] + 0 * x,
            y + 0 * a[:, None],
            (y1 + b)[:, None] + 0 * x,
        ]
    )
    return cv2.remap(
        im,
        (xx - 0.5).reshape(-1, 80).astype("f"),
        (yy - 0.5).reshape(-1, 80).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(4, 2, 40, 80, 3)
