"""Tests for single-name Credit Default Swap (CDS) pricing."""

import unittest

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.credit.cir import CIRHazardRateModel, CIRHazardRateParams
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.pricing_engine import (
    benchmark_price_credit_default_swap,
    price_credit_default_swap,
)
from xvasim.qmc import RandomSequenceType


class TestCreditDefaultSwapPricing(unittest.TestCase):
    """Unit tests for analytical and Monte Carlo CDS pricing."""

    def setUp(self) -> None:
        self.credit_model = CIRHazardRateModel(
            kappa_ann=0.5,
            theta_ann=0.03,
            sigma_ann=0.10,
            lambda_0_ann=0.02,
        )
        self.credit_params = CIRHazardRateParams(
            kappa_ann=0.5,
            theta_ann=0.03,
            sigma_ann=0.10,
            lambda_0_ann=0.02,
        )
        self.tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
        self.ir_model = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=np.exp(-0.03 * self.tenors),
        )
        self.lgm_model = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=self.tenors,
                discount_factors=np.exp(-0.03 * self.tenors),
            )
        )

    def test_benchmark_flat_hazard_par_spread(self) -> None:
        """Par spread matches LGD x roughly constant hazard for a low-vol credit curve."""
        flat_model = CIRHazardRateModel(
            kappa_ann=0.1,
            theta_ann=0.02,
            sigma_ann=0.001,
            lambda_0_ann=0.02,
        )
        res = benchmark_price_credit_default_swap(
            model=flat_model,
            recovery_rate=0.4,
            maturity_yrs=5.0,
            notional=1.0,
        )
        self.assertIn("price", res)
        self.assertAlmostEqual(float(res["price"]), 0.0, places=9)
        self.assertAlmostEqual(
            float(res["fair_spread_ann"]),
            0.6 * 0.02,
            places=3,
        )

    def test_benchmark_par_spread_consistency(self) -> None:
        """A CDS priced at its par spread has exactly zero value."""
        par = benchmark_price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=None,
            maturity_yrs=5.0,
            notional=10000.0,
        )
        spread = float(par["fair_spread_ann"])
        self.assertGreater(spread, 0.0)
        self.assertAlmostEqual(float(par["price"]), 0.0, places=8)
        self.assertAlmostEqual(float(par["protection_leg_pv"]), float(par["premium_leg_pv"]), places=8)

        struck = price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=spread,
            maturity_yrs=5.0,
            notional=10000.0,
            n_paths=None,
        )
        self.assertAlmostEqual(float(struck["price"]), 0.0, places=8)

    def test_benchmark_manual_leg_valuation(self) -> None:
        """Verify the analytical CDS legs against a manual survival-curve calculation."""
        pay_freq = 0.5
        maturity = 3.0
        lgd = 0.6
        coupon = 0.02
        pay_times = np.array([pay_freq * (k + 1) for k in range(round(maturity / pay_freq))])
        survival = self.credit_model.survival_probability(pay_times)
        q_prev = np.concatenate((np.array([1.0]), survival[:-1]))
        protection = lgd * float(np.sum((q_prev - survival) * 1.0))
        premium = coupon * pay_freq * float(np.sum(survival))

        res = benchmark_price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=coupon,
            maturity_yrs=maturity,
            pay_freq_yrs=pay_freq,
            notional=1.0,
        )
        self.assertAlmostEqual(float(res["protection_leg_pv"]), protection, places=8)
        self.assertAlmostEqual(float(res["premium_leg_pv"]), premium, places=8)
        self.assertAlmostEqual(
            float(res["price"]),
            protection - premium,
            places=8,
        )

    def test_benchmark_with_rate_model_discounting(self) -> None:
        """Discounting via an IR model is applied consistently to both legs."""
        pay_freq = 0.5
        maturity = 5.0
        lgd = 0.6
        coupon = 0.02
        pay_times = np.array([pay_freq * (k + 1) for k in range(round(maturity / pay_freq))])
        dfs = np.array(
            [float(self.ir_model.interpolate_discount_factor(t)) for t in pay_times]
        )
        survival = self.credit_model.survival_probability(pay_times)
        q_prev = np.concatenate((np.array([1.0]), survival[:-1]))
        protection = lgd * float(np.sum((q_prev - survival) * dfs))
        premium = coupon * pay_freq * float(np.sum(survival * dfs))

        res = benchmark_price_credit_default_swap(
            model=self.credit_model,
            rate_model=self.ir_model,
            coupon_rate_ann=coupon,
            maturity_yrs=maturity,
            pay_freq_yrs=pay_freq,
            notional=1.0,
        )
        np.testing.assert_allclose(res["discount_factors"], dfs)
        self.assertAlmostEqual(float(res["protection_leg_pv"]), protection, places=8)
        self.assertAlmostEqual(float(res["premium_leg_pv"]), premium, places=8)
        self.assertAlmostEqual(float(res["price"]), protection - premium, places=8)

    def test_benchmark_buyer_seller_symmetry(self) -> None:
        """The protection seller position is the exact negative of the buyer."""
        buyer = benchmark_price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.03,
            maturity_yrs=5.0,
            notional=1000.0,
            is_buyer=True,
        )
        seller = benchmark_price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.03,
            maturity_yrs=5.0,
            notional=1000.0,
            is_buyer=False,
        )
        self.assertAlmostEqual(float(buyer["price"]), -float(seller["price"]), places=10)

    def test_notional_scaling(self) -> None:
        """CDS price scales linearly with notional."""
        base = price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1.0,
            n_paths=None,
        )
        scaled = price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1234.0,
            n_paths=None,
        )
        self.assertAlmostEqual(float(scaled["price"]), 1234.0 * float(base["price"]), places=8)

    def test_accepts_cir_params(self) -> None:
        """benchmark_price_credit_default_swap accepts CIRHazardRateParams directly."""
        res = benchmark_price_credit_default_swap(
            model=self.credit_params,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=100.0,
        )
        self.assertIn("price", res)
        res_model = benchmark_price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=100.0,
        )
        self.assertAlmostEqual(float(res["price"]), float(res_model["price"]), places=10)

    def test_mc_convergence_flat_discounting(self) -> None:
        """Monte Carlo CDS pricing converges with flat discounting."""
        res = price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1000.0,
            n_paths=20000,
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

    def test_mc_convergence_with_rate_model(self) -> None:
        """Monte Carlo CDS pricing converges when discounting with an IR model."""
        for ir_model in (self.ir_model, self.lgm_model):
            res = price_credit_default_swap(
                model=self.credit_model,
                rate_model=ir_model,
                coupon_rate_ann=0.025,
                maturity_yrs=5.0,
                notional=1000.0,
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

    def test_mc_seller_is_negative_buyer(self) -> None:
        """Monte Carlo seller NPV is approximately the negative of the buyer NPV."""
        buyer = price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1000.0,
            is_buyer=True,
            n_paths=20000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        seller = price_credit_default_swap(
            model=self.credit_model,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1000.0,
            is_buyer=False,
            n_paths=20000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        self.assertAlmostEqual(float(buyer["price"]), -float(seller["price"]), places=8)

    def test_invalid_model_raises_type_error(self) -> None:
        """An invalid credit model type raises TypeError."""
        with self.assertRaises(TypeError):
            benchmark_price_credit_default_swap(
                model="not-a-model",  # type: ignore[arg-type]
                coupon_rate_ann=0.02,
            )
        with self.assertRaises(TypeError):
            price_credit_default_swap(
                model=None,  # type: ignore[arg-type]
                coupon_rate_ann=0.02,
            )

    def test_validation_errors(self) -> None:
        """Invalid CDS inputs raise ValueError."""
        with self.assertRaises(ValueError):
            price_credit_default_swap(
                model=self.credit_model,
                recovery_rate=1.0,
                coupon_rate_ann=0.02,
            )
        with self.assertRaises(ValueError):
            price_credit_default_swap(
                model=self.credit_model,
                recovery_rate=-0.1,
                coupon_rate_ann=0.02,
            )
        with self.assertRaises(ValueError):
            price_credit_default_swap(
                model=self.credit_model,
                maturity_yrs=0.0,
                coupon_rate_ann=0.02,
            )
        with self.assertRaises(ValueError):
            price_credit_default_swap(
                model=self.credit_model,
                coupon_rate_ann=-0.01,
            )
        with self.assertRaises(ValueError):
            benchmark_price_credit_default_swap(
                model=self.credit_model,
                pay_freq_yrs=0.0,
                coupon_rate_ann=0.02,
            )


if __name__ == "__main__":
    unittest.main()
