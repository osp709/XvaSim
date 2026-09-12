"""Tests for Forward Rate Agreement (FRA) pricing."""

import unittest

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.ir.cir import CIRInterestRateModel
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.models.ir.vasicek import VasicekModel
from xvasim.pricing_engine import (
    benchmark_price_forward_rate_agreement,
    price_forward_rate_agreement,
)
from xvasim.qmc import RandomSequenceType


class TestForwardRateAgreementPricing(unittest.TestCase):
    """Unit tests for analytical and Monte Carlo FRA pricing."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0])
        self.dom_dfs = np.exp(-0.03 * self.tenors)

        self.lgm_params = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([30.0]),
            sigma_values_ann=np.array([0.008]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dom_dfs,
        )
        self.lgm_model = LGMModel(self.lgm_params)
        self.hw_model = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dom_dfs,
        )
        self.vasicek_model = VasicekModel(
            kappa_ann=0.15,
            theta_ann=0.03,
            sigma_ann=0.015,
            r0_ann=0.03,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dom_dfs,
        )
        self.cir_model = CIRInterestRateModel(
            kappa_ann=0.2,
            theta_ann=0.03,
            sigma_ann=0.08,
            r0_ann=0.03,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dom_dfs,
        )

    def test_benchmark_matches_manual_forward_rate(self) -> None:
        """Verify the analytical FRA benchmark against a manual forward-rate calculation."""
        start, end, notional = 1.0, 2.5, 10000.0
        p_start = np.exp(-0.03 * start)
        p_end = np.exp(-0.03 * end)
        tau = end - start
        forward_rate = (p_start / p_end - 1.0) / tau

        res = benchmark_price_forward_rate_agreement(
            model=self.hw_model,
            fixed_rate_ann=0.03,
            start_yrs=start,
            end_yrs=end,
            notional=notional,
        )
        self.assertIn("price", res)
        self.assertAlmostEqual(float(res["forward_rate"]), float(forward_rate), places=12)
        self.assertAlmostEqual(float(res["tau_yrs"]), tau, places=12)
        self.assertAlmostEqual(float(res["start_discount_factor"]), float(p_start), places=12)
        self.assertAlmostEqual(float(res["end_discount_factor"]), float(p_end), places=12)

        expected = notional * tau * (forward_rate - 0.03) * p_end
        self.assertAlmostEqual(float(res["price"]), float(expected), places=9)
        self.assertAlmostEqual(float(res["floating_leg_pv"]), float(notional * forward_rate * tau * p_end), places=9)
        self.assertAlmostEqual(float(res["fixed_leg_pv"]), float(notional * 0.03 * tau * p_end), places=9)

    def test_benchmark_at_forward_rate_is_par(self) -> None:
        """An FRA struck at the forward rate has zero value."""
        res = benchmark_price_forward_rate_agreement(
            model=self.hw_model,
            fixed_rate_ann=0.0,
            start_yrs=1.0,
            end_yrs=2.0,
            notional=1000.0,
        )
        self.assertAlmostEqual(float(res["price"]), float(res["floating_leg_pv"]), places=9)

        par = price_forward_rate_agreement(
            model=self.hw_model,
            fixed_rate_ann=float(res["forward_rate"]),
            start_yrs=1.0,
            end_yrs=2.0,
            notional=1000.0,
            n_paths=None,
        )
        self.assertAlmostEqual(float(par["price"]), 0.0, places=9)

    def test_benchmark_payer_receiver_symmetry(self) -> None:
        """The receiver FRA is the exact negative of the payer FRA."""
        payer = benchmark_price_forward_rate_agreement(
            model=self.hw_model,
            fixed_rate_ann=0.035,
            start_yrs=1.0,
            end_yrs=2.5,
            notional=5000.0,
            is_payer=True,
        )
        receiver = benchmark_price_forward_rate_agreement(
            model=self.hw_model,
            fixed_rate_ann=0.035,
            start_yrs=1.0,
            end_yrs=2.5,
            notional=5000.0,
            is_payer=False,
        )
        self.assertAlmostEqual(float(payer["price"]), -float(receiver["price"]), places=10)

    def test_benchmark_accepts_lgm_params(self) -> None:
        """benchmark_price_forward_rate_agreement accepts LGMParams directly."""
        res = benchmark_price_forward_rate_agreement(
            model=self.lgm_params,
            fixed_rate_ann=0.03,
            start_yrs=0.5,
            end_yrs=1.0,
            notional=100.0,
        )
        self.assertIn("price", res)
        res_model = benchmark_price_forward_rate_agreement(
            model=self.lgm_model,
            fixed_rate_ann=0.03,
            start_yrs=0.5,
            end_yrs=1.0,
            notional=100.0,
        )
        self.assertAlmostEqual(float(res["price"]), float(res_model["price"]), places=12)

    def test_notional_scaling(self) -> None:
        """FRA price scales linearly with notional."""
        base = price_forward_rate_agreement(
            model=self.lgm_model,
            fixed_rate_ann=0.04,
            start_yrs=1.0,
            end_yrs=1.5,
            notional=1.0,
            n_paths=None,
        )
        scaled = price_forward_rate_agreement(
            model=self.lgm_model,
            fixed_rate_ann=0.04,
            start_yrs=1.0,
            end_yrs=1.5,
            notional=777.0,
            n_paths=None,
        )
        self.assertAlmostEqual(float(scaled["price"]), 777.0 * float(base["price"]), places=9)

    def test_mc_convergence_all_models(self) -> None:
        """Monte Carlo FRA pricing matches the analytical benchmark across models."""
        models = [self.lgm_model, self.hw_model, self.vasicek_model, self.cir_model]
        for mdl in models:
            res = price_forward_rate_agreement(
                model=mdl,
                fixed_rate_ann=0.035,
                start_yrs=1.0,
                end_yrs=2.5,
                notional=10000.0,
                n_paths=2000,
                random_type=RandomSequenceType.SOBOL,
                seed=42,
            )
            self.assertIn("price", res)
            self.assertIn("std_error", res)
            self.assertIn("analytical_benchmark_price", res)
            assert_mc_within_bounds(
                res["price"],
                res["std_error"],
                res["analytical_benchmark_price"],
                num_std=3.5,
            )

    def test_start_zero_uses_deterministic_path(self) -> None:
        """A FRA with start=0 prices off the deterministic discount curve in MC."""
        for mdl in (self.lgm_model, self.hw_model):
            res = price_forward_rate_agreement(
                model=mdl,
                fixed_rate_ann=0.03,
                start_yrs=0.0,
                end_yrs=1.0,
                notional=1000.0,
                n_paths=500,
                random_type=RandomSequenceType.SOBOL,
                seed=7,
            )
            self.assertAlmostEqual(
                float(res["price"]),
                float(res["analytical_benchmark_price"]),
                places=5,
            )

    def test_mc_receiver_mirrors_payer(self) -> None:
        """Monte Carlo receiver FRA is approximately the negative of the payer."""
        payer = price_forward_rate_agreement(
            model=self.lgm_model,
            fixed_rate_ann=0.04,
            start_yrs=1.0,
            end_yrs=2.0,
            notional=5000.0,
            is_payer=True,
            n_paths=4000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        receiver = price_forward_rate_agreement(
            model=self.lgm_model,
            fixed_rate_ann=0.04,
            start_yrs=1.0,
            end_yrs=2.0,
            notional=5000.0,
            is_payer=False,
            n_paths=4000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        self.assertAlmostEqual(
            float(payer["price"]),
            -float(receiver["price"]),
            delta=2.0 * float(payer["std_error"]),
        )

    def test_validation_errors(self) -> None:
        """Invalid FRA inputs raise ValueError."""
        with self.assertRaises(ValueError):
            price_forward_rate_agreement(
                model=self.lgm_model,
                fixed_rate_ann=0.03,
                start_yrs=-0.5,
                end_yrs=1.0,
            )
        with self.assertRaises(ValueError):
            price_forward_rate_agreement(
                model=self.lgm_model,
                fixed_rate_ann=0.03,
                start_yrs=1.0,
                end_yrs=1.0,
            )
        with self.assertRaises(ValueError):
            benchmark_price_forward_rate_agreement(
                model=self.lgm_model,
                fixed_rate_ann=0.03,
                start_yrs=2.0,
                end_yrs=1.0,
            )


if __name__ == "__main__":
    unittest.main()
