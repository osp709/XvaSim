"""Tests for European swaption pricing."""

import unittest

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.pricing import (
    benchmark_price_bermudan_swaption,
    benchmark_price_swaption,
    price_swaption,
)
from xvasim.pricing.ir import _lgm_state_moments
from xvasim.qmc import RandomSequenceType


class TestSwaptionPricing(unittest.TestCase):
    """Unit tests for analytical and Monte Carlo swaption pricing."""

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

    def test_benchmark_reports_fair_swap_rate_and_annuity(self) -> None:
        """The benchmark reports the forward swap rate and annuity keyed to the expiry."""
        expiry, swap_tenor, pay_freq = 1.0, 5.0, 0.5
        res = benchmark_price_swaption(
            model=self.lgm_model,
            expiry_yrs=expiry,
            swap_tenor_yrs=swap_tenor,
            fixed_rate_ann=0.03,
            notional=1000.0,
        )
        n_periods = round(swap_tenor / pay_freq)
        pay_times = np.array(
            [expiry + pay_freq * (k + 1) for k in range(n_periods)]
        )
        p_annuity = float(np.sum(pay_freq * np.exp(-0.03 * pay_times)))
        p_expiry = float(np.exp(-0.03 * expiry))
        p_end = float(np.exp(-0.03 * pay_times[-1]))
        expected_rate = (p_expiry - p_end) / p_annuity
        self.assertAlmostEqual(float(res["forward_swap_rate"]), float(expected_rate), places=10)
        self.assertAlmostEqual(float(res["annuity"]), p_annuity, places=10)
        self.assertGreater(float(res["normal_vol_ann"]), 0.0)
        self.assertTrue(np.all(res["payment_times_yrs"] == pay_times))

    def test_benchmark_zero_expiry_is_intrinsic(self) -> None:
        """A swaption with zero expiry prices at its intrinsic value."""
        for is_payer in (True, False):
            res = benchmark_price_swaption(
                model=self.lgm_model,
                expiry_yrs=0.0,
                swap_tenor_yrs=5.0,
                fixed_rate_ann=0.035,
                notional=1000.0,
                is_payer=is_payer,
            )
            intrinsic = float(res["annuity"]) * (float(res["forward_swap_rate"]) - 0.035) * 1000.0
            self.assertAlmostEqual(
                float(res["price"]),
                max(intrinsic if is_payer else -intrinsic, 0.0),
                places=7,
            )

    def test_benchmark_put_call_parity(self) -> None:
        """Payer minus receiver benchmark prices matches the discounted swap PV.

        The LGM short-rate convention
        ``r(t) = f(0,t) + e^{-kappa t}x(t) + 1/2 e^{-2 kappa t} zeta(t)``
        leaves the bank-account discount factor a near-martingale: the model
        reproduces ``E^Q[D(0,T)] = P(0,T)`` only to ~5e-6 at ``T=1`` (see the
        "Known & Intended Behavior Notes" in ``docs/FIXES_AND_COVERAGE.md``),
        so parity holds to ~1e-4 relative of notional. A 0.5 absolute
        tolerance on notional 1000 covers that model-level bias.
        """
        expiry, swap_tenor, strike = 1.0, 5.0, 0.035
        payer = benchmark_price_swaption(
            model=self.lgm_model,
            expiry_yrs=expiry,
            swap_tenor_yrs=swap_tenor,
            fixed_rate_ann=strike,
            notional=1000.0,
            is_payer=True,
        )
        receiver = benchmark_price_swaption(
            model=self.lgm_model,
            expiry_yrs=expiry,
            swap_tenor_yrs=swap_tenor,
            fixed_rate_ann=strike,
            notional=1000.0,
            is_payer=False,
        )
        parity = float(payer["annuity"]) * (float(payer["forward_swap_rate"]) - strike) * 1000.0
        self.assertAlmostEqual(
            float(payer["price"]) - float(receiver["price"]),
            parity,
            delta=0.5,
        )

    def test_payer_price_decreases_with_strike(self) -> None:
        """Payer swaption benchmark price is monotonically decreasing in strike."""
        p1 = benchmark_price_swaption(
            model=self.lgm_model,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.028,
            notional=1000.0,
        )["price"]
        p2 = benchmark_price_swaption(
            model=self.lgm_model,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.035,
            notional=1000.0,
        )["price"]
        self.assertGreater(float(p1), float(p2))

    def test_benchmark_accepts_lgm_params(self) -> None:
        """benchmark_price_swaption accepts LGMParams directly."""
        res_params = benchmark_price_swaption(
            model=self.lgm_params,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
        )
        res_model = benchmark_price_swaption(
            model=self.lgm_model,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
        )
        self.assertAlmostEqual(float(res_params["price"]), float(res_model["price"]), places=10)

    def test_non_lgm_benchmark_requires_mc(self) -> None:
        """The analytical benchmark is LGM-only; other models must use MC."""
        with self.assertRaises(ValueError):
            benchmark_price_swaption(
                model=self.hw_model,
                expiry_yrs=1.0,
                swap_tenor_yrs=5.0,
                fixed_rate_ann=0.03,
            )
        res = price_swaption(
            model=self.hw_model,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        self.assertIn("price", res)
        self.assertNotIn("analytical_benchmark_price", res)

    def test_mc_convergence_lgm(self) -> None:
        """Monte Carlo swaption pricing converges to the exact LGM benchmark."""
        res = price_swaption(
            model=self.lgm_model,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
            n_paths=6000,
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

    def test_mc_receiver_convergence_lgm(self) -> None:
        """Monte Carlo receiver swaption converges to the exact LGM benchmark."""
        res = price_swaption(
            model=self.lgm_model,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.035,
            notional=1000.0,
            is_payer=False,
            n_paths=6000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_mc_zero_expiry_matches_intrinsic(self) -> None:
        """Monte Carlo swaption with zero expiry matches the deterministic intrinsic value."""
        res = price_swaption(
            model=self.lgm_model,
            expiry_yrs=0.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.02,
            notional=1000.0,
            n_paths=500,
            random_type=RandomSequenceType.SOBOL,
            seed=1,
        )
        self.assertAlmostEqual(float(res["price"]), float(res["analytical_benchmark_price"]), places=7)

    def test_benchmark_kappa_zero_lgm(self) -> None:
        """The LGM benchmark handles kappa=0 (H(t)=t) and converges in MC."""
        lgm0 = LGMModel(
            LGMParams(
                kappa_ann=0.0,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dom_dfs,
            )
        )
        bm = benchmark_price_swaption(
            model=lgm0,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
        )
        self.assertGreater(float(bm["price"]), 0.0)
        self.assertGreater(float(bm["normal_vol_ann"]), 0.0)
        res = price_swaption(
            model=lgm0,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
            n_paths=4000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            float(bm["price"]),
            num_std=3.5,
        )

    def test_state_moments_zero_expiry(self) -> None:
        """The LGM state moment helper returns zero moments at t=0."""
        moments = _lgm_state_moments(self.lgm_model, 0.0)
        self.assertEqual(moments, (0.0, 0.0, 0.0, 0.0))

    def test_benchmark_matches_single_exercise_bermudan(self) -> None:
        """A one-date Bermudan is a European swaption and must agree exactly.

        This pins the kink-aware conditional-discount quadrature: the previous
        2D Gauss-Hermite rule integrated across the exercise kink and was
        ~1.1% high on every case below.
        """
        cases = [
            (1.0, 2.0, 0.03, True),
            (1.0, 2.0, 0.03, False),
            (1.0, 5.0, 0.03, True),
            (1.0, 5.0, 0.03, False),
            (2.0, 10.0, 0.02, True),
            (3.0, 5.0, 0.035, False),
            (5.0, 10.0, 0.03, True),
        ]
        for expiry, tenor, strike, is_payer in cases:
            with self.subTest(expiry=expiry, tenor=tenor, strike=strike):
                european = benchmark_price_swaption(
                    model=self.lgm_model,
                    expiry_yrs=expiry,
                    swap_tenor_yrs=tenor,
                    fixed_rate_ann=strike,
                    notional=1000.0,
                    is_payer=is_payer,
                )
                bermudan = benchmark_price_bermudan_swaption(
                    model=self.lgm_model,
                    exercise_times_yrs=[expiry],
                    swap_maturity_yrs=expiry + tenor,
                    fixed_rate_ann=strike,
                    notional=1000.0,
                    is_payer=is_payer,
                )
                self.assertAlmostEqual(
                    float(european["price"]),
                    float(bermudan["price"]),
                    places=7,
                )

    def test_benchmark_european_reference_values(self) -> None:
        """Regression pins for the exact LGM European swaption benchmark."""
        references = [
            ((1.0, 2.0, 0.03, True), 5.864166156425161),
            ((1.0, 5.0, 0.03, True), 13.461303427140908),
            ((1.0, 5.0, 0.03, False), 12.324068920249951),
            ((2.0, 10.0, 0.02, True), 88.02310097009865),
        ]
        for (expiry, tenor, strike, is_payer), expected in references:
            with self.subTest(expiry=expiry, tenor=tenor, strike=strike):
                price = benchmark_price_swaption(
                    model=self.lgm_model,
                    expiry_yrs=expiry,
                    swap_tenor_yrs=tenor,
                    fixed_rate_ann=strike,
                    notional=1000.0,
                    is_payer=is_payer,
                )["price"]
                self.assertAlmostEqual(float(price), expected, places=8)

    def test_benchmark_without_interior_exercise_boundary(self) -> None:
        """Deep in/out-of-the-money cases have no kink inside the state grid.

        The swap value then keeps a constant sign over the integration domain,
        so the kink-aware quadrature degenerates to a single smooth panel.
        """
        references = [
            (-0.5, True, 2371.1760654980562),
            (-0.5, False, 0.0),
            (0.5, True, 0.0),
            (0.5, False, 2100.595313730558),
        ]
        for strike, is_payer, expected in references:
            with self.subTest(strike=strike, is_payer=is_payer):
                price = benchmark_price_swaption(
                    model=self.lgm_model,
                    expiry_yrs=1.0,
                    swap_tenor_yrs=5.0,
                    fixed_rate_ann=strike,
                    notional=1000.0,
                    is_payer=is_payer,
                )["price"]
                self.assertAlmostEqual(float(price), expected, places=8)

    def test_benchmark_zero_volatility_is_deterministic(self) -> None:
        """With zero state variance the swaption collapses to its intrinsic value."""
        zero_vol = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.0]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dom_dfs,
            )
        )
        for strike in (0.01, 0.03, 0.05):
            for is_payer in (True, False):
                with self.subTest(strike=strike, is_payer=is_payer):
                    res = benchmark_price_swaption(
                        model=zero_vol,
                        expiry_yrs=1.0,
                        swap_tenor_yrs=5.0,
                        fixed_rate_ann=strike,
                        notional=1000.0,
                        is_payer=is_payer,
                    )
                    intrinsic = float(res["annuity"]) * (
                        float(res["forward_swap_rate"]) - strike
                    )
                    expected = 1000.0 * max(
                        intrinsic if is_payer else -intrinsic, 0.0
                    )
                    self.assertAlmostEqual(
                        float(res["price"]), expected, places=10
                    )

    def test_validation_errors(self) -> None:
        """Invalid swaption inputs raise ValueError."""
        with self.assertRaises(ValueError):
            price_swaption(
                model=self.lgm_model,
                expiry_yrs=-1.0,
                swap_tenor_yrs=5.0,
                fixed_rate_ann=0.03,
            )
        with self.assertRaises(ValueError):
            price_swaption(
                model=self.lgm_model,
                expiry_yrs=1.0,
                swap_tenor_yrs=0.0,
                fixed_rate_ann=0.03,
            )
        with self.assertRaises(ValueError):
            benchmark_price_swaption(
                model=self.lgm_model,
                expiry_yrs=1.0,
                swap_tenor_yrs=5.0,
                fixed_rate_ann=0.03,
                pay_freq_yrs=-0.5,
            )


if __name__ == "__main__":
    unittest.main()
