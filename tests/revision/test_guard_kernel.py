"""Check semantics on synthetic arrays without loading evaluation workloads."""

import sys
from pathlib import Path
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "revision"))
import run_replays as core

from guard_kernel import (
    DEFAULT, SIZE_CAP, CDF_ONLY, SAMPLED_MEAN, INTEGRATED, SNAPSHOT, build_kernel,
    size_cap, smaller_cdf, wait_risk, veto_override, conditional_residual, uniform,
)


class GuardKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = build_kernel()
        cls.bank = np.array([.01, .02, .04, .15, .5], dtype=np.float64)
        cls.offsets = np.array([0, len(cls.bank)], dtype=np.int64)
        cls.prefix = np.r_[0, cls.bank.cumsum()]
        cls.means = np.array([cls.bank.mean()])
        cls.variances = np.array([cls.bank.var()])
        cls.speeds = np.array([1., 1.5])
        cls.workers = np.array([1, 1], dtype=np.int64)
        cls.scales = np.ones(5)
        cls.weights = (
            np.zeros((1, 16), dtype=np.float32), np.ones(1, dtype=np.float32),
            np.ones((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32),
            np.ones((2, 1), dtype=np.float32), np.array([1., 0.], dtype=np.float32),
        )
        cls.fixture = np.array([
            [0., .02, .15, .45, .14],
            [.02, .02, .15, .12, .17],
            [.07, .02, .15, .02, .19],
            [.10, .02, .15, .14, .14],
            [.70, .02, .15, .02, .17],
        ])

    def base_args(self, x, guard=True):
        return (x, np.zeros(len(x), dtype=np.int64), x[:, 1].copy(), self.speeds, self.workers,
                self.scales, self.weights, 0, guard, True, 1., self.bank, self.offsets,
                self.prefix, self.means, .005, .005)

    def alternative(self, x, mode, limit=np.inf, cdf=None, guard=True):
        cdf_values, cdf_offsets = cdf if cdf is not None else (self.bank, self.offsets)
        return type(self).kernel(*self.base_args(x, guard), mode, np.array([.2]), limit,
                                 cdf_values, cdf_offsets, self.variances, 42, 16)

    def test_switching_diagnostic_output_preserves_baseline_trajectory(self):
        archive = core.replay(*self.base_args(self.fixture))
        for mode in (DEFAULT, SIZE_CAP, CDF_ONLY, SNAPSHOT):
            result = self.alternative(self.fixture, mode)
            np.testing.assert_array_equal(archive, result[:, :10])
        self.assertTrue((archive[:, 1] != archive[:, 2]).any())

    def test_cap_only_vetoes_existing_overrides_above_limit(self):
        self.assertEqual(veto_override(1, 0, .01, .20, .6, .6, SIZE_CAP), (1, .01, 0))
        self.assertEqual(veto_override(1, 0, .01, .20, .61, .6, SIZE_CAP), (0, .20, 1))
        self.assertEqual(veto_override(0, 0, .20, .20, .61, .6, SIZE_CAP), (0, .20, 0))
        capped = self.alternative(self.fixture, SIZE_CAP, .0)
        np.testing.assert_array_equal(capped[:, :10], core.replay(*self.base_args(self.fixture, guard=False)))
        self.assertGreater(int(capped[:, 10].sum()), 0)
        self.assertTrue(np.all(capped[:, 14] <= capped[:, 13]))

    def test_size_cap_uses_training_request_weights(self):
        bank = np.r_[np.full(19, .4), [2.]]
        scores, limit = size_cap(bank, np.array([0, 19, 20]))
        np.testing.assert_array_equal(scores, [.4, 2.])
        self.assertEqual(limit, .4)

    def test_subsample_reduces_guard_cdf_only(self):
        cdf = smaller_cdf(self.bank, self.offsets, 2)
        self.assertEqual(len(cdf[0]), 2)
        self.assertTrue(np.isin(cdf[0], self.bank).all())
        np.testing.assert_array_equal(cdf[0], smaller_cdf(self.bank, self.offsets, 2)[0])
        default = self.alternative(self.fixture, DEFAULT, guard=False)
        direct = self.alternative(self.fixture, CDF_ONLY, cdf=cdf, guard=False)
        # Different guard-CDF risk estimates may be logged, but the policy stays fixed.
        columns = [0, 1, 2, 5, 6, 7, 8, 9]
        np.testing.assert_array_equal(default[:, columns], direct[:, columns])

    def test_equal_waits_reduce_both_risks_to_point_plugin(self):
        sample = np.array([1., 2., 5.])
        const = np.array([1., 1.])
        self.assertEqual(wait_risk(sample, 1., 3., 1., const, SAMPLED_MEAN),
                         wait_risk(sample, 1., 3., 1., const, INTEGRATED))
        separated = np.array([0., 2.])
        self.assertAlmostEqual(wait_risk(sample, 1., 3., 1., separated, INTEGRATED), .5)
        self.assertAlmostEqual(wait_risk(sample, 1., 3., 1., separated, SAMPLED_MEAN), 1/3)

    def test_conditional_sampler_and_tail_fallback(self):
        self.assertAlmostEqual(conditional_residual(0, .03, self.bank, self.offsets, self.means, .0), .01)
        self.assertAlmostEqual(conditional_residual(0, .51, self.bank, self.offsets, self.means, .9), self.means[0])
        u = [uniform(42, 8, i, 0) for i in range(16)]
        self.assertEqual(len(set(u)), 16)
        self.assertTrue(all(0 < val < 1 for val in u))

    def test_hidden_service_demand_cannot_change_earlier_routing(self):
        changed = self.fixture.copy()
        changed[0, 3] = 1.45
        for mode in (SIZE_CAP, CDF_ONLY, SAMPLED_MEAN, INTEGRATED):
            kwargs = {"limit": .12} if mode == SIZE_CAP else {}
            if mode == CDF_ONLY:
                kwargs["cdf"] = smaller_cdf(self.bank, self.offsets, 2)
            a = self.alternative(self.fixture, mode, **kwargs)
            b = self.alternative(changed, mode, **kwargs)
            np.testing.assert_array_equal(a[:4, 1:5], b[:4, 1:5])


if __name__ == "__main__":
    unittest.main(verbosity=2)
