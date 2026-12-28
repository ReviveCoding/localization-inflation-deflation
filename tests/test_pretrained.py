"""Array checks run everywhere. Set LILD_WEIGHTS to test the published ZIP."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lild import api, li15
from lild.infer import example
from lild.pretrained import SEEDS, Weights, search_caps
from lild.raw import raw_direction


class Inputs(unittest.TestCase):
    def test_caps(self):
        _, rows = example()
        batch = api.encode(rows)
        scenario_cap = search_caps(rows, batch)
        np.testing.assert_equal(scenario_cap, raw_direction([rows[0]["scenarios"]], batch.L))
        rows[0]["search"] = api.decode(batch.b, scenario_cap)[0]
        with self.assertRaises(ValueError):
            search_caps(rows, batch)
        del rows[0]["scenarios"]
        np.testing.assert_allclose(search_caps(rows, batch), scenario_cap)
        for bad in ([81, 40, 270, 170], [-1, 40, 269, 170], [12, 25, 235, np.nan]):
            rows[0]["search"] = bad
            with self.assertRaises(ValueError):
                search_caps(rows, batch)

    def test_corrupt_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.zip"
            path.write_bytes(b"unrecognized weight file")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Weights(path)


@unittest.skipUnless(
    os.environ.get("LILD_WEIGHTS")
    and importlib.util.find_spec("torch")
    and importlib.util.find_spec("cv2"),
    "Requires LILD_WEIGHTS, PyTorch and OpenCV",
)
class ReleaseWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)
        cls.weights = Weights(os.environ["LILD_WEIGHTS"])
        cls.full = "starter" not in cls.weights.asset

    def test_ensemble_and_starter(self):
        image, rows = example()
        box = self.weights.refine(rows, image)
        parts = [self.weights.refine(rows, image, seeds=[s]) for s in SEEDS]
        np.testing.assert_allclose(box, np.mean(parts, axis=0), rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            box, [[80.00432, 62.91068, 233.46426, 152.16884]], rtol=0, atol=0.02
        )
        with self.assertRaises(ValueError):
            self.weights.refine(rows, None)
        if not self.full:
            with self.assertRaisesRegex(ValueError, "full weight archive"):
                self.weights.refine(rows, image, route="T")

    def test_inflation_tables(self):
        if not self.full:
            self.skipTest("Full ZIP only")
        _, rows = example()
        b = api.encode(rows)
        refs = {
            l: {
                name: np.minimum(b.L, size)
                for name, size in zip(("CompetitiveJoint", "TreeRank", "LIrank"), (0.8, 0.7, 0.6))
            }
            for l in range(1, 5)
        }
        for detector in ("s", "m"):
            params = self.weights.inflation(detector)
            for level in range(1, 5):
                caps = li15.predict(params, b.X, b.L, refs, level)
                self.assertEqual(set(caps), set(li15.NAMES))
                for value in caps.values():
                    self.assertTrue(((value >= 0) & (value <= b.L)).all())

    def test_all_models_and_actions(self):
        if not self.full:
            self.skipTest("Full ZIP only")
        from lild.patch import boundary_patch

        image, rows = example()
        b = api.encode(rows)
        b.patch = np.stack([boundary_patch(image, b.b[0], rows[0]["score"])])
        caps = np.stack([search_caps(rows, b), np.zeros_like(b.L)], axis=1)
        for route in ("D", "T"):
            for tier in range(1, 5):
                for visual in (True, False):
                    with self.subTest(route=route, tier=tier, visual=visual):
                        y = self.weights.predict(b, caps, route=route, tier=tier, visual=visual)
                        self.assertEqual(y.shape, (1, 2, 20, 4))
                        self.assertTrue(np.isfinite(y).all())
                        self.assertTrue(
                            ((y >= -0.49 - 1e-10) & (y <= caps[:, :, None] + 1e-10)).all()
                        )
