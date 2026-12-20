"""External benchmarks: Bermudan swaptions, 1F/2F LGM & QuantLib G2++ invariants.

References:
- Damiano Brigo and Fabio Mercurio (2006), "Interest Rate Models — Theory and
  Practice", Ch. 4 (G2++ / 2F Gaussian and Bermudan swaption valuation).
- QuantLib (`Examples/BermudanSwaption/BermudanSwaption.cpp` and
  `test-suite/bermudanswaption.cpp`) co-terminal xNCy Bermudan swaption structures
  and G2++ equal-mean-reversion reduction.
- Leif Andersen and Vladimir Piterbarg (2010), "Interest Rate Modeling", Ch. 10-12
  (Linear Gauss-Markov rolling T-forward backward induction & LSM lower bounds).
"""

import unittest

import numpy as np
import pytest

from xvasim import (
    LGMModel,
    RandomSequenceType,
    SwaptionTrade,
    TwoFactorLGM,
    TwoFactorLGMParams,
    benchmark_price_bermudan_swaption,
    benchmark_price_swaption,
    compute_greeks,
    price_bermudan_swaption,
)


def _flat_lgm(rate: float = 0.03, kappa: float = 0.03, sigma: float = 0.01) -> LGMModel:
    tenors = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 7.0, 10.0, 15.0])
    dfs = np.exp(-rate * tenors)
    return LGMModel(
        kappa_ann=kappa,
        sigma_grid_yrs=np.array([1.0, 5.0, 10.0, 15.0]),
        sigma_values_ann=np.array([sigma, sigma, sigma, sigma]),
        discount_curve_yrs=tenors,
        discount_factors=dfs,
    )


@pytest.mark.benchmark
class TestBermudanAndLGMBenchmarks(unittest.TestCase):
    """Verify co-terminal Bermudan swaption & 2F-LGM / G2++ structural benchmarks."""

    def test_single_exercise_bermudan_matches_european_across_moneyness(self) -> None:
        """Single-exercise Bermudan must reproduce European LGM benchmark exactly."""
        lgm = _flat_lgm(rate=0.035, kappa=0.05, sigma=0.012)
        notional = 10_000.0
        for is_payer in (True, False):
            for strike in (0.025, 0.035, 0.045):
                with self.subTest(is_payer=is_payer, strike=strike):
                    euro = benchmark_price_swaption(
                        model=lgm,
                        expiry_yrs=2.0,
                        swap_tenor_yrs=5.0,
                        fixed_rate_ann=strike,
                        pay_freq_yrs=1.0,
                        notional=notional,
                        is_payer=is_payer,
                    )
                    berm = benchmark_price_bermudan_swaption(
                        model=lgm,
                        exercise_times_yrs=[2.0],
                        swap_maturity_yrs=7.0,
                        fixed_rate_ann=strike,
                        pay_freq_yrs=1.0,
                        notional=notional,
                        is_payer=is_payer,
                    )
                    self.assertAlmostEqual(
                        float(berm["price"]),
                        float(euro["price"]),
                        places=5,
                    )

    def test_coterminal_bermudan_ladder_monotonicity_and_lsm_lower_bound(self) -> None:
        """Verify 10NC1 >= 10NC2 >= 10NC5 >= max(Euro) and LSM lower bound."""
        lgm = _flat_lgm(rate=0.03, kappa=0.04, sigma=0.01)
        notional = 10_000.0
        strike = 0.03

        # QuantLib / Brigo-Mercurio style co-terminal 10NCy structures
        ex_10nc1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        ex_10nc2 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        ex_10nc5 = [5.0, 6.0, 7.0, 8.0, 9.0]

        p_10nc1 = float(
            benchmark_price_bermudan_swaption(
                model=lgm,
                exercise_times_yrs=ex_10nc1,
                swap_maturity_yrs=10.0,
                fixed_rate_ann=strike,
                pay_freq_yrs=1.0,
                notional=notional,
                is_payer=True,
            )["price"]
        )
        p_10nc2 = float(
            benchmark_price_bermudan_swaption(
                model=lgm,
                exercise_times_yrs=ex_10nc2,
                swap_maturity_yrs=10.0,
                fixed_rate_ann=strike,
                pay_freq_yrs=1.0,
                notional=notional,
                is_payer=True,
            )["price"]
        )
        p_10nc5 = float(
            benchmark_price_bermudan_swaption(
                model=lgm,
                exercise_times_yrs=ex_10nc5,
                swap_maturity_yrs=10.0,
                fixed_rate_ann=strike,
                pay_freq_yrs=1.0,
                notional=notional,
                is_payer=True,
            )["price"]
        )

        # Every co-terminal Bermudan dominates its constituent European swaptions
        euro_max = max(
            float(
                benchmark_price_swaption(
                    model=lgm,
                    expiry_yrs=ex_t,
                    swap_tenor_yrs=10.0 - ex_t,
                    fixed_rate_ann=strike,
                    pay_freq_yrs=1.0,
                    notional=notional,
                    is_payer=True,
                )["price"]
            )
            for ex_t in ex_10nc1
        )
        self.assertGreater(p_10nc1, euro_max)
        self.assertGreater(p_10nc1, p_10nc2)
        self.assertGreater(p_10nc2, p_10nc5)

        # Cross-fitted LSM provides an out-of-sample lower bound close to exact
        lsm_res = price_bermudan_swaption(
            model=lgm,
            exercise_times_yrs=ex_10nc5,
            swap_maturity_yrs=10.0,
            fixed_rate_ann=strike,
            pay_freq_yrs=1.0,
            notional=notional,
            is_payer=True,
            n_paths=2000,
            n_steps_per_year=12,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        lsm_p = float(lsm_res["price"])
        lsm_se = float(lsm_res["std_error"])
        self.assertLessEqual(lsm_p, p_10nc5 + 3.0 * lsm_se)
        self.assertGreater(lsm_p, 0.90 * p_10nc5)

    def test_two_factor_lgm_matches_g2pp_equal_mean_reversion_limit(self) -> None:
        """Verify TwoFactorLGM matches 1F LGM with sigma_eff=sqrt(s1^2+s2^2)."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 7.0, 10.0, 15.0])
        dfs = np.exp(-0.03 * tenors)
        grid = np.array([1.0, 5.0, 10.0, 15.0])
        sigma_1 = np.array([0.006, 0.008, 0.009, 0.007])
        sigma_2 = np.array([0.008, 0.006, 0.012, 0.009])
        sigma_eff = np.sqrt(sigma_1**2 + sigma_2**2)
        kappa = 0.04

        two_f = TwoFactorLGM(
            params=TwoFactorLGMParams(
                kappa_ann=kappa,
                sigma_grid_yrs=grid,
                sigma_values_ann=np.vstack([sigma_1, sigma_2]),
                discount_curve_yrs=tenors,
                discount_factors=dfs,
            )
        )
        equiv_1f = LGMModel(
            kappa_ann=kappa,
            sigma_grid_yrs=grid,
            sigma_values_ann=sigma_eff,
            discount_curve_yrs=tenors,
            discount_factors=dfs,
        )

        # Zero-coupon bond equivalence
        for t_val, big_t, state in ((1.0, 5.0, 0.02), (3.0, 10.0, -0.015)):
            state_arr = np.array([state], dtype=np.float64)
            self.assertAlmostEqual(
                float(two_f.zero_coupon_bond(t_val, big_t, state_arr)[0]),
                float(equiv_1f.zero_coupon_bond(t_val, big_t, state_arr)[0]),
                places=12,
            )

        # European swaption & AD Greeks equivalence
        euro_2f = benchmark_price_swaption(
            model=two_f,
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.032,
            pay_freq_yrs=0.5,
            notional=100_000.0,
        )
        euro_1f = benchmark_price_swaption(
            model=equiv_1f,
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.032,
            pay_freq_yrs=0.5,
            notional=100_000.0,
        )
        self.assertAlmostEqual(float(euro_2f["price"]), float(euro_1f["price"]), places=8)

        trade = SwaptionTrade(
            trade_id="swpt_g2_limit",
            notional=100_000.0,
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.032,
            pay_freq_yrs=0.5,
            is_payer=True,
        )
        g_2f = compute_greeks(trade, two_f)
        g_1f = compute_greeks(trade, equiv_1f)
        for key in ("price", "rho", "vega", "convexity"):
            self.assertAlmostEqual(float(g_2f[key]), float(g_1f[key]), places=6)

        # Bermudan swaption equivalence
        berm_2f = benchmark_price_bermudan_swaption(
            model=two_f,
            exercise_times_yrs=[1.0, 2.0, 3.0, 4.0],
            swap_maturity_yrs=5.0,
            fixed_rate_ann=0.03,
            pay_freq_yrs=1.0,
            notional=100_000.0,
        )
        berm_1f = benchmark_price_bermudan_swaption(
            model=equiv_1f,
            exercise_times_yrs=[1.0, 2.0, 3.0, 4.0],
            swap_maturity_yrs=5.0,
            fixed_rate_ann=0.03,
            pay_freq_yrs=1.0,
            notional=100_000.0,
        )
        self.assertAlmostEqual(float(berm_2f["price"]), float(berm_1f["price"]), places=8)
