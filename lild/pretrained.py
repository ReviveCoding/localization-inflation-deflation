"""Read fitted LI and LD parameters directly from a release ZIP.

Check the archive digest before opening it and verify each requested
model against the manifest. All parameters are numeric NumPy arrays.
"""

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from . import adapter, api, li15
from .patch import boundary_patch
from .raw import raw_direction

SEEDS = tuple(range(1501, 1506))
ACTIONS = (
    "directional",
    "bidirectional",
    "occupancy",
    "exchange",
    "adaptive",
    "calibrated",
    "robust",
    "mixture",
    "sequential",
    "joint",
    "single",
    "whole",
    "mean",
    "median",
    "direct",
    "residual",
    "translation",
    "shape",
    "uncalibrated",
    "neutral",
)


def _ld_name(route, tier, visual, seed):
    if route not in ("D", "T") or tier not in range(1, 5) or seed not in SEEDS:
        raise ValueError("Expected D or T, tier 1 to 4 and seed 1501 to 1505")
    if not isinstance(visual, (bool, np.bool_)):
        raise ValueError("Choose visual=True or visual=False")
    return f"ld/{route}_t{tier}_v{int(visual)}_{seed}.npz"


class Weights:
    """Open a starter ensemble or the full archive, including LI risk tables."""

    def __init__(self, path):
        allowed = json.loads(Path(__file__).with_name("assets.json").read_text("utf-8"))
        path = Path(path)
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("Unexpected archive size for this release")
        self._buffer = path.read_bytes()
        digest = hashlib.sha256(self._buffer).hexdigest()
        if digest not in allowed.values():
            raise ValueError("SHA-256 mismatch. Use an unmodified weight ZIP from this release.")
        self.asset = next(k for k, value in allowed.items() if value == digest)
        with zipfile.ZipFile(io.BytesIO(self._buffer)) as z:
            manifest = json.loads(z.read("manifest.json"))
            self._index = manifest["sha256"]
            if manifest["format"] != 1 or set(z.namelist()) != set(self._index) | {"manifest.json"}:
                raise ValueError("Invalid release manifest")

    def _arrays(self, key):
        if key not in self._index:
            raise ValueError(f"{key} requires the full weight archive")
        with zipfile.ZipFile(io.BytesIO(self._buffer)) as z:
            blob = z.read(key)
        if hashlib.sha256(blob).hexdigest() != self._index[key]:
            raise ValueError(f"Checksum mismatch for {key}")
        with np.load(io.BytesIO(blob), allow_pickle=False) as source:
            arrays = dict(source)
        if not all(v.dtype.kind in "fiu" and np.isfinite(v).all() for v in arrays.values()):
            raise ValueError(f"Invalid numeric array in {key}")
        return arrays

    def inflation(self, detector="s"):
        """Return LI 1.5 parameters for li15.predict at all four levels."""
        if detector not in ("s", "m"):
            raise ValueError("Expected s or m for the YOLOv5 calibration")
        a = self._arrays(f"li/{detector}.npz")
        return {
            level: {
                "tables": list(zip(a[f"cuts{level}"], a[f"risk{level}"])),
                "params": dict(zip(li15.NAMES[4:], a[f"params{level}"])),
            }
            for level in range(1, 5)
        }

    def deflation(self, *, seed, route="D", tier=4, visual=True):
        """Load one fitted network, its decision heads and any transfer parameters."""
        import torch

        a = self._arrays(_ld_name(route, tier, visual, seed))
        network = dict(
            tier=tier,
            visual=visual,
            seed=seed,
            center=torch.from_numpy(a["center"]),
            scale=torch.from_numpy(a["scale"]),
            temperature=float(a["temperature"]),
            state={k[4:]: torch.from_numpy(v) for k, v in a.items() if k.startswith("net.")},
        )
        heads = {
            head: tuple(a[f"head.{head}.{i}"] for i in range(8))
            for head in ("gain", "direct", "mix", "joint")
        }
        knobs = {k: int(a[k]) for k in ("theta", "neutral", "best")}
        return network, heads, a.get("transfer"), knobs

    def predict(self, batch, caps, *, route="D", tier=4, visual=True, seeds=SEEDS, device="cpu"):
        """Average offsets over seeds after evaluating all 20 actions per search region."""
        from . import net12

        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Supply distinct seeds or use the five-seed default")
        n = len(batch.b)
        if visual and (
            getattr(batch, "patch", None) is None
            or batch.patch.shape != (n, 4, 2, 40, 80, 3)
            or batch.patch.dtype != np.uint8
        ):
            raise ValueError("Visual weights require uint8 BGR boundary patches")
        ix = np.arange(n)
        total = None
        for seed in seeds:
            network, heads, transform, knobs = self.deflation(
                seed=seed, route=route, tier=tier, visual=visual
            )
            draws, aux = net12.draws(network, batch, ix, device=device, return_aux=True)
            if transform is not None:
                draws = adapter.transfer(batch, ix, draws, transform)
            out = api.refine(batch, caps, draws, aux, tier=tier, learned=heads, knobs=knobs)
            if total is None:
                total = np.zeros_like(out)
            total += out
        return total / len(seeds)

    def refine(
        self,
        records,
        image=None,
        *,
        route="D",
        tier=4,
        visual=True,
        seeds=SEEDS,
        device="cpu",
        action="robust",
    ):
        """Return one refined XYXY box per record in a single image."""
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action}")
        records = list(records)
        batch = api.encode(records)
        caps = search_caps(records, batch)
        if visual:
            if image is None or any(tuple(r["image_wh"]) != image.shape[1::-1] for r in records):
                raise ValueError("Supply a BGR image matching image_wh for every record")
            batch.patch = np.stack(
                [boundary_patch(image, b, r["score"]) for b, r in zip(batch.b, records)]
            )
        decisions = self.predict(
            batch, caps, route=route, tier=tier, visual=visual, seeds=seeds, device=device
        )
        return api.decode(batch.b, decisions[:, 0, ACTIONS.index(action)])


def search_caps(records, batch):
    """Use a supplied outer XYXY rectangle or exactly 100 expansion draws."""
    result = []
    for i, item in enumerate(records):
        if ("search" in item) == ("scenarios" in item):
            raise ValueError(
                "Each detection needs either search or scenarios, but cannot have both"
            )
        if "scenarios" in item:
            scenarios = np.asarray(item["scenarios"], dtype=float)
            result.append(raw_direction(scenarios[None], batch.L[i : i + 1])[0])
            continue
        outer = np.asarray(item["search"], dtype=float)
        if outer.shape != (4,) or not np.isfinite(outer).all():
            raise ValueError("Expected finite XYXY search limits")
        b = batch.b[i]
        wh = b[2:] - b[:2]
        cap = (outer - b) / np.r_[-wh, wh]
        if (cap < 0).any() or (cap > batch.L[i] + 1e-10).any():
            raise ValueError("Search box must contain the anchor and fit in the frame")
        result.append(np.minimum(cap, batch.L[i]))
    return np.stack(result)
