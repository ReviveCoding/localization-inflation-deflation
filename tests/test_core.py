import csv
import itertools
import unittest
from pathlib import Path

import numpy as np

from lild import api, li15
from lild.demo import example
from lild.raw import raw_direction
from tests.test_policy import test_policy


def fixture(n=32):
    rng = np.random.default_rng(71)
    records = []
    for i in range(n):
        a = np.array([40, 35, 94 + i % 4, 75], float)
        c = a + rng.uniform(-3, 3, (4, 4))
        records.append(
            dict(
                id=f"frame{i}_0",
                image_wh=(165, 125),
                score=0.85,
                baseline=a,
                candidates=np.c_[c, [0.62, 0.53, 0.48, 0.21]] if i % 7 else [],
            )
        )
    return api.encode(records)


class TestComponents(unittest.TestCase):
    def test_native_against_numpy(self):
        test_policy()

    def test_shapes_and_order(self):
        q = fixture()
        with (Path(__file__).resolve().parents[1] / "results" / "policies.csv").open() as f:
            registry = list(csv.DictReader(f))
        names = [row["li_id"] for row in registry[:660:10]]
        d = np.arange(2 * 66 * 20 * 4).reshape(2, 66, 20, 4)
        out = api.registered_outputs(d, names)
        self.assertEqual(out.shape, (2, 670, 4))
        for j, row in enumerate(registry):
            i = names.index(row["li_id"])
            k = int(row["key"][-2:]) - 1 + (10 if row["kind"] == "control" else 0)
            np.testing.assert_array_equal(out[:, j], d[:, i, k])
        np.testing.assert_allclose(
            api.decode(q.b, q.L), np.tile([0, 0, 165, 125], (len(q.b), 1)), atol=1e-10
        )
        np.testing.assert_allclose(api.decode(q.b, q.L * 0), q.b)
        self.assertEqual(q.X.shape, (32, 84))
        self.assertFalse(q.C[0].any())
        self.assertTrue((q.X[:, 12] == (q.C[:, :, 4] > 0).sum(axis=1)).all())

    def test_raw_exact(self):
        gen = np.random.default_rng(27)
        y = gen.uniform(size=(4, 100, 4))
        y[1] = np.round(y[1], 1)
        y[2, :95] = 0.0
        y[3, :, 0] = 0.0
        got = raw_direction(y, np.ones((len(y), 4)))
        for a, d in zip(y, got):
            choices = list(itertools.product(*np.sort(a, axis=0)[-6:].T))
            p = np.array(choices)
            ok = (a[None] <= p[:, None]).all(2).sum(1) >= 95
            cost = np.prod(1 + p[:, :2] + p[:, 2:], axis=1)
            self.assertGreaterEqual((a <= d).all(1).sum(), 95)
            self.assertAlmostEqual(np.prod(1 + d[:2] + d[2:]), cost[ok].min(), places=12)

    def test_ten_li_policies(self):
        gen = np.random.default_rng(707)
        batch = fixture()
        x, L = batch.X, batch.L
        # These arrays stand in for the three earlier rank and joint baselines.
        raw = {
            k: {
                a: np.minimum(L, gen.uniform(0.50, 0.88, L.shape))
                for a in ("TreeRank", "LIrank", "CompetitiveJoint")
            }
            for k in li15.TARGETS
        }
        y = np.minimum(L, gen.normal(0.03, 0.06, L.shape))
        y[::3, 0] = 0.57
        train = np.arange(24)
        split = lambda sl: {k: {a: d[sl] for a, d in v.items()} for k, v in raw.items()}
        fit = li15.fit(x[train], y[train], L[train], split(train), groups=train // 2)
        for level in li15.TARGETS:
            sl = slice(24, None)
            ans = li15.predict(fit, x[sl], L[sl], split(sl), level)
            self.assertEqual(list(ans), li15.NAMES)
            for distances in ans.values():
                self.assertTrue(np.isfinite(distances).all())
                self.assertTrue(((0 <= distances) & (distances <= L[sl])).all())

    def test_check_bad_data(self):
        with self.assertRaises(ValueError):
            raw_direction(np.ones((3, 100, 4)), np.zeros((3, 4)))
        with self.assertRaises(ValueError):
            api.encode(
                [
                    dict(
                        image_wh=[8, 8],
                        baseline=[2, 0, 6, 7],
                        score=0.2,
                        candidates=[[2, 1, 5, 7, 0.5]],
                    )
                ]
            )
        with self.assertRaises(ValueError):
            api.encode([dict(image_wh=[8, 8], baseline=[2, 3, 1, 7], score=0.2, candidates=[])])

    def test_demo(self):
        row, cap, results, covered = example()
        self.assertGreaterEqual(covered, 95)
        self.assertEqual(results.shape, (20, 4))
        self.assertTrue((results[:, :2] >= cap[:2] - 1e-9).all())
        self.assertTrue((results[:, 2:] <= cap[2:] + 1e-9).all())
        self.assertTrue((results[:, 2:] > results[:, :2]).all())


if __name__ == "__main__":
    unittest.main()
