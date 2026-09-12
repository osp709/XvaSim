"""Tests for STIR (short-term) interest rate future pricing."""

import unittest

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.pricing_engine import (
    benchmark_price_stir_future,
    price_stir_future,
)
from xvasim.qmc import RandomSequenceType


class TestSTIRFuturePricing(unittest.TestCase):
    """Unit tests for analytical and Monte Carlo STIR future pricing."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
        self.dom_dfs = np.exp(-0.03 * self.tenors)
        self.lgm = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dom_dfs,
            )
        )
        self.hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dom_dfs,
        )

    def test_zero_maturity_is_deterministic_forward(self) -> None:
        bench = benchmark_price_stir_future(self.lgm, maturity_yrs=0.0)
        fwd = (np.exp(0.03 * 0.25) - 1.0) / 0.25
        self.assertAlmostEqual(bench["expected_rate_ann"], fwd, places=10)
        self.assertAlmostEqual(bench["price"], 100.0 * (1.0 - fwd), places=10)
        self.assertAlmostEqual(bench["convexity_adjustment_ann"], 0.0, places=10)

    def test_convexity_adjustment_is_positive(self) -> None:
        res = benchmark_price_stir_future(self.lgm, maturity_yrs=1.0)
        self.assertGreater(res["expected_rate_ann"], res["forward_rate_ann"])
        self.assertGreater(res["convexity_adjustment_ann"], 0.0)

    def test_future_price_decreases_with_maturity(self) -> None:
        price_short = benchmark_price_stir_future(self.lgm, maturity_yrs=0.25)["price"]
        price_long = benchmark_price_stir_future(self.lgm, maturity_yrs=2.0)["price"]
        self.assertLess(price_long, price_short)

    def test_mc_matches_benchmark_lgm(self) -> None:
        res = price_stir_future(
            self.lgm,
            maturity_yrs=1.0,
            index_tenor_yrs=0.25,
            notional=1.0,
            n_paths=10000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_mc_under_hull_white(self) -> None:
        res = price_stir_future(
            self.hw,
            maturity_yrs=1.0,
            index_tenor_yrs=0.25,
            n_paths=10000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        self.assertTrue(np.isfinite(res["price"]))
        self.assertNotIn("analytical_benchmark_price", res)

    def test_none_paths_returns_benchmark(self) -> None:
        bench = benchmark_price_stir_future(self.lgm, maturity_yrs=1.0)
        res = price_stir_future(self.lgm, maturity_yrs=1.0, n_paths=None)
        self.assertAlmostEqual(res["price"], bench["price"], places=12)

    def test_non_lgm_benchmark_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_price_stir_future(self.hw, maturity_yrs=1.0)
        with self.assertRaises(ValueError):
            price_stir_future(self.hw, maturity_yrs=1.0, n_paths=None)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            price_stir_future(self.lgm, maturity_yrs=-0.5)
        with self.assertRaises(ValueError):
            price_stir_future(self.lgm, maturity_yrs=1.0, index_tenor_yrs=0.0)
        with self.assertRaises(ValueError):
            benchmark_price_stir_future(self.lgm, maturity_yrs=-0.25)
        with self.assertRaises(ValueError):
            benchmark_price_stir_future(self.lgm, maturity_yrs=1.0, index_tenor_yrs=0.0)

    def test_maturity_zero_mc_matches_forward(self) -> None:
        res = price_stir_future(
            self.lgm,
            maturity_yrs=0.0,
            index_tenor_yrs=0.25,
            n_paths=1000,
        )
        fwd = (np.exp(0.03 * 0.25) - 1.0) / 0.25
        self.assertAlmostEqual(res["expected_rate_ann"], fwd, places=10)
        self.assertEqual(res["std_error"], 0.0)

    def test_tenor_custom_runs(self) -> None:
        res = benchmark_price_stir_future(self.lgm, maturity_yrs=1.0, index_tenor_yrs=0.5)
        self.assertTrue(np.isfinite(res["price"]))
        self.assertAlmostEqual(res["index_tenor_yrs"], 0.5, places=12)

    def test_kappa_zero_runs(self) -> None:
        zero_kappa = LGMModel(
            LGMParams(
                kappa_ann=0.0,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dom_dfs,
            )
        )
        res = benchmark_price_stir_future(zero_kappa, maturity_yrs=1.0)
        self.assertTrue(np.isfinite(res["price"]))


if __name__ == "__main__":
    unittest.main()
