"""Tests for interest rate cap / floor pricing."""

import unittest

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.pricing import (
    benchmark_price_cap_floor,
    price_cap_floor,
)
from xvasim.pricing.ir import (
    _lgm_joint_moments,
    _lgm_state_moments,
)
from xvasim.qmc import RandomSequenceType


class TestInterestRateCapFloorPricing(unittest.TestCase):
    """Unit tests for analytical and Monte Carlo cap / floor pricing."""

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

    def test_benchmark_decomposes_into_caplets(self) -> None:
        res = benchmark_price_cap_floor(
            self.lgm,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
        )
        self.assertAlmostEqual(
            float(res["price"]),
            float(np.sum(res["caplet_prices"])),
            places=12,
        )
        self.assertEqual(len(res["caplet_prices"]), 8)
        self.assertEqual(len(res["caplet_reset_times_yrs"]), 8)

    def test_first_caplet_is_known_fixing(self) -> None:
        res = benchmark_price_cap_floor(
            self.lgm,
            last_maturity_yrs=1.0,
            strike_rate_ann=0.029,
            direction="cap",
            notional=1000.0,
        )
        tau = 0.25
        p0_pay = np.exp(-0.03 * 0.25)
        intrinsic = max(res["forward_rates"][0] - 0.029, 0.0)
        manual = 1000.0 * tau * intrinsic * p0_pay
        self.assertAlmostEqual(float(res["caplet_prices"][0]), manual, places=12)

    def test_forward_rates_are_positive_and_ordered(self) -> None:
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
        dfs = np.exp(-0.02 * tenors - 0.005 * tenors**2)
        upward = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([3.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=tenors,
                discount_factors=dfs,
            )
        )
        res = benchmark_price_cap_floor(
            upward,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.02,
            direction="floor",
            notional=1.0,
        )
        self.assertTrue(np.all(res["forward_rates"] > 0.0))
        self.assertTrue(res["forward_rates"][-1] > res["forward_rates"][0])

    def test_floor_positive_when_strike_above_forwards(self) -> None:
        res = benchmark_price_cap_floor(
            self.lgm,
            last_maturity_yrs=1.0,
            strike_rate_ann=0.05,
            direction="floor",
            notional=1000.0,
        )
        self.assertGreater(res["price"], 0.0)

    def test_cap_mc_matches_benchmark_lgm(self) -> None:
        res = price_cap_floor(
            self.lgm,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_floor_mc_matches_benchmark_lgm(self) -> None:
        res = price_cap_floor(
            self.lgm,
            last_maturity_yrs=1.0,
            strike_rate_ann=0.035,
            direction="floor",
            notional=1000.0,
            n_paths=2000,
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
        res = price_cap_floor(
            self.hw,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        self.assertTrue(np.isfinite(res["price"]))
        self.assertNotIn("analytical_benchmark_price", res)

    def test_none_paths_returns_benchmark(self) -> None:
        bench = benchmark_price_cap_floor(
            self.lgm,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
        )
        res = price_cap_floor(
            self.lgm,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
            n_paths=None,
        )
        self.assertAlmostEqual(res["price"], bench["price"], places=12)

    def test_non_lgm_benchmark_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_price_cap_floor(
                self.hw,
                last_maturity_yrs=2.0,
                strike_rate_ann=0.03,
                direction="cap",
            )
        with self.assertRaises(ValueError):
            price_cap_floor(
                self.hw,
                last_maturity_yrs=2.0,
                strike_rate_ann=0.03,
                direction="cap",
                n_paths=None,
            )

    def test_invalid_direction_raises(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_price_cap_floor(
                self.lgm,
                last_maturity_yrs=1.0,
                strike_rate_ann=0.03,
                direction="straddle",
            )
        non_str_direction: object = 1
        with self.assertRaises(TypeError):
            price_cap_floor(
                self.lgm,
                last_maturity_yrs=1.0,
                strike_rate_ann=0.03,
                direction=non_str_direction,  # type: ignore[arg-type]
            )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            price_cap_floor(
                self.lgm,
                last_maturity_yrs=1.0,
                strike_rate_ann=0.03,
                start_yrs=2.0,
            )
        with self.assertRaises(ValueError):
            price_cap_floor(
                self.lgm,
                last_maturity_yrs=1.0,
                strike_rate_ann=-0.01,
            )
        with self.assertRaises(ValueError):
            price_cap_floor(
                self.lgm,
                last_maturity_yrs=1.0,
                strike_rate_ann=0.03,
                freq_yrs=0.0,
            )

    def test_start_in_future_first_caplet_uses_gh(self) -> None:
        res = price_cap_floor(
            self.lgm,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
            start_yrs=1.0,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_kappa_zero_benchmark(self) -> None:
        zero_kappa = LGMModel(
            LGMParams(
                kappa_ann=0.0,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dom_dfs,
            )
        )
        res = benchmark_price_cap_floor(
            zero_kappa,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
        )
        self.assertTrue(np.isfinite(res["price"]))
        self.assertGreater(res["price"], 0.0)

    def test_joint_moments_consistent_with_single_time(self) -> None:
        var_x, var_i, cov_xi, psi2 = _lgm_joint_moments(self.lgm, 1.0, 1.0)
        var_x1, var_i1, cov_ix1, psi2_1 = _lgm_state_moments(self.lgm, 1.0)
        self.assertAlmostEqual(var_x, var_x1, places=12)
        self.assertAlmostEqual(var_i, var_i1, places=10)
        self.assertAlmostEqual(cov_xi, cov_ix1, places=8)
        self.assertAlmostEqual(psi2, psi2_1, places=12)

    def test_joint_moments_zero_time(self) -> None:
        var_x, var_i, cov_xi, psi2 = _lgm_joint_moments(self.lgm, 0.0, 0.5)
        self.assertEqual(cov_xi, 0.0)
        self.assertGreater(var_i, 0.0)
        self.assertGreater(psi2, 0.0)
        self.assertEqual(var_x, 0.0)

    def test_joint_moments_zero_integration_end(self) -> None:
        var_x, var_i, cov_xi, psi2 = _lgm_joint_moments(self.lgm, 1.0, 0.0)
        self.assertGreater(var_x, 0.0)
        self.assertEqual(var_i, 0.0)
        self.assertEqual(cov_xi, 0.0)
        self.assertEqual(psi2, 0.0)

    def test_negative_start_yrs_raises(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_price_cap_floor(
                self.lgm,
                last_maturity_yrs=1.0,
                strike_rate_ann=0.03,
                direction="cap",
                start_yrs=-0.5,
            )


if __name__ == "__main__":
    unittest.main()
