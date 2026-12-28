"""Optional CPU integration tests. All inputs are synthetic."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from lild import adapter, api, policy
from tests.test_core import fixture


def installed(name):
    return importlib.util.find_spec(name) is not None


class LearningTests(unittest.TestCase):
    @unittest.skipUnless(installed("scipy"), "Requires scipy")
    def test_statistics(self):
        from lild.statistics import trade, holm, iut_from_group_sums

        rng = np.random.default_rng(66)
        trade(rng.uniform(-0.2, 0.2, (2000, 4)), rng.uniform(-0.2, 0.2, (2000, 4)))
        np.testing.assert_allclose(holm([0.03, 0.01, 0.9]), [0.06, 0.03, 0.9])
        self.assertIsNone(iut_from_group_sums(np.ones(5), np.ones((5, 3)), draws=64))
        p = iut_from_group_sums(np.ones(30), rng.normal(size=(30, 3)), draws=128)
        self.assertTrue(0 <= p <= 1)

    @unittest.skipUnless(installed("torch") and installed("cv2"), "Requires torch and OpenCV")
    def test_joint_fit_and_inference(self):
        import torch
        from lild.patch import boundary_patch
        from lild import net12

        torch.set_num_threads(1)
        gen = np.random.default_rng(2026)
        n = 24
        q = fixture(n)
        q.y = gen.normal(0, 0.025, (n, 4))
        q.group = np.arange(n)
        q.ids = np.array([f"example{i}_0" for i in range(n)])
        q.complete_gt = True
        q.patch = np.stack(
            [
                boundary_patch(gen.integers(0, 256, (125, 165, 3), dtype=np.uint8), b, 0.85)
                for b in q.b
            ]
        )
        self.assertEqual(q.patch.shape, (n, 4, 2, 40, 80, 3))
        # Two disjoint folds for policy training. Separate temperature and evaluation sets.
        fit, cal, test = np.arange(16), np.arange(16, 20), np.arange(20, 24)

        def model(idx):
            ck = net12.fit(q, idx, 4, True, 1501, epochs=1, device="cpu")
            return net12.calibrate(ck, q, cal, device="cpu")

        no_targets = SimpleNamespace(**{k: getattr(q, k) for k in ("b", "L", "X", "C", "patch")})

        def sample(ck, idx):
            return net12.draws(ck, no_targets, idx, return_aux=True)

        parts = [sample(model(fit[8:]), fit[:8]), sample(model(fit[:8]), fit[8:])]
        draws = np.concatenate([p[0] for p in parts])
        aux = {key: np.concatenate([p[1][key] for p in parts]) for key in parts[0][1]}
        args = adapter.inputs(q, fit, 4, draws, aux)
        weights = policy.fit(draws, np.minimum(q.L[fit], 0.5), *args, q.y[fit], groups=q.group[fit])
        target = SimpleNamespace(**{k: v[test] for k, v in vars(no_targets).items()})
        y, h = sample(model(fit), test)
        cap = np.minimum(target.L, 0.35)
        output = api.refine(target, cap, y, h, learned=weights)
        self.assertEqual(output.shape, (4, 1, 20, 4))
        self.assertTrue(np.isfinite(output).all())
        trans = adapter.estimate(q, fit, draws)
        shifted = adapter.transfer(target, np.arange(4), y, trans)
        self.assertEqual(shifted.shape, y.shape)
        self.assertTrue((shifted <= target.L[:, None] + 1e-7).all())


if __name__ == "__main__":
    unittest.main()
