"""External benchmarks: Andersen (2008) Heston cases and Lewis (2001) reference.

References:
- Leif Andersen (2008), "Simple and efficient simulation of the Heston stochastic
  volatility model", Journal of Computational Finance, 11(3), 1-42.
- Alan Lewis (2001), "A simple option formula for general jump-diffusion and other
  exponential Levy processes".
- Hansjorg Albrecher, Philipp Mayer, Wim Schoutens, and Jurgen Tistaert (2007),
  "The Little Heston Trap", Wilmott Magazine.
"""

import unittest

import numpy as np
import pytest
from scipy.integrate import quad

from tests.helpers.assertions import assert_mc_within_bounds, assert_put_call_parity
from xvasim import (
    FXEuropeanOptionTrade,
    HestonFXModel,
    OptionType,
    Portfolio,
    RandomSequenceType,
    simulate_portfolio_exposure,
)


def _lewis_albrecher_reference_call(
    spot: float,
    strike: float,
    maturity_yrs: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    r_dom: float = 0.0,
    r_for: float = 0.0,
) -> float:
    """Independent high-precision Lewis (2001) / Albrecher (2007) Heston call pricer."""
    df_d = float(np.exp(-r_dom * maturity_yrs))
    df_f = float(np.exp(-r_for * maturity_yrs))
    fwd = spot * df_f / df_d
    x_log = float(np.log(fwd / strike))

    def integrand(u: float) -> float:
        xi = u - 0.5j
        beta = kappa - rho * sigma_v * 1j * xi
        d = np.sqrt(beta**2 + (sigma_v**2) * (u**2 + 0.25))
        g = (beta - d) / (beta + d)
        exp_dt = np.exp(-d * maturity_yrs)
        sig_sq = sigma_v**2
        c_val = (kappa * theta / sig_sq) * (
            (beta - d) * maturity_yrs
            - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
        )
        d_val = ((beta - d) / sig_sq) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
        phi = np.exp(c_val + d_val * v0)
        return float(np.real(np.exp(1j * u * x_log) * phi) / (u**2 + 0.25))

    integral, _ = quad(integrand, 0.0, np.inf, epsabs=1e-11, epsrel=1e-11, limit=250)
    return df_d * (fwd - float(np.sqrt(fwd * strike)) / float(np.pi) * integral)


# Andersen (2008) Table 1 parameter sets (S0=100, r_d=r_f=0).
# All three cases violate the Feller condition 2*kappa*theta >= sigma_v^2.
_ANDERSEN_CASES: tuple[
    tuple[str, float, float, float, float, float, float, dict[float, float]], ...
] = (
    (
        "Case_I_LongFX",
        0.5,
        0.04,
        1.0,
        -0.9,
        0.04,
        10.0,
        {70.0: 35.84976970, 100.0: 13.08467014, 140.0: 0.29577444},
    ),
    (
        "Case_II_LongIR",
        0.3,
        0.04,
        0.9,
        -0.5,
        0.04,
        15.0,
        {70.0: 37.16966472, 100.0: 16.64922292, 140.0: 5.13819049},
    ),
    (
        "Case_III_Equity",
        1.0,
        0.09,
        1.0,
        -0.3,
        0.09,
        5.0,
        {70.0: 38.77204410, 100.0: 21.79528774, 140.0: 9.98306782},
    ),
)


@pytest.mark.benchmark
class TestHestonAndersen2008Benchmarks(unittest.TestCase):
    """Benchmark HestonFXModel against Andersen (2008) and Lewis (2001)."""

    def test_andersen_2008_cases_closed_form_and_conditional(self) -> None:
        """Verify closed_form and conditional_option_price match reference prices."""
        spot = 100.0
        for name, kappa, theta, sigma_v, rho, v0, maturity, expected in _ANDERSEN_CASES:
            model = HestonFXModel(
                spot_fx=spot,
                v_0=v0,
                kappa_ann=kappa,
                theta_ann=theta,
                sigma_v_ann=sigma_v,
                rho=rho,
                domestic_rate_ann=0.0,
                foreign_rate_ann=0.0,
            )
            self.assertFalse(model.is_feller_satisfied)

            for strike, ref_price in expected.items():
                with self.subTest(case=name, strike=strike):
                    quad_ref = _lewis_albrecher_reference_call(
                        spot=spot,
                        strike=strike,
                        maturity_yrs=maturity,
                        v0=v0,
                        kappa=kappa,
                        theta=theta,
                        sigma_v=sigma_v,
                        rho=rho,
                    )
                    self.assertAlmostEqual(quad_ref, ref_price, places=6)

                    cf_call = model.closed_form_option_price(
                        strike=strike,
                        maturity_yrs=maturity,
                        option_type="call",
                    )
                    cond_call = float(
                        model.conditional_option_price(
                            spot=spot,
                            variance=v0,
                            strike=strike,
                            remaining_maturity_yrs=maturity,
                            option_type="call",
                        )
                    )
                    # conditional_option_price uses Lewis + BS control variate (~1e-6)
                    self.assertAlmostEqual(cond_call, ref_price, places=5)
                    # closed_form_option_price uses Heston 1993 P1/P2 on [0, 100] (~1e-4)
                    self.assertAlmostEqual(cf_call, ref_price, places=3)

                    cf_put = model.closed_form_option_price(
                        strike=strike,
                        maturity_yrs=maturity,
                        option_type="put",
                    )
                    cond_put = float(
                        model.conditional_option_price(
                            spot=spot,
                            variance=v0,
                            strike=strike,
                            remaining_maturity_yrs=maturity,
                            option_type="put",
                        )
                    )
                    assert_put_call_parity(
                        call_price=cond_call,
                        put_price=cond_put,
                        forward_price=spot,
                        discount_factor=1.0,
                        strike=strike,
                        tolerance=1e-6,
                    )
                    assert_put_call_parity(
                        call_price=cf_call,
                        put_price=cf_put,
                        forward_price=spot,
                        discount_factor=1.0,
                        strike=strike,
                        tolerance=1e-6,
                    )

    def test_conditional_option_price_with_rates_against_lewis_quad(self) -> None:
        """Verify conditional_option_price matches independent Lewis quad with carry."""
        model = HestonFXModel(
            spot_fx=1.12,
            v_0=0.025,
            kappa_ann=1.2,
            theta_ann=0.03,
            sigma_v_ann=0.45,
            rho=-0.55,
            domestic_rate_ann=0.04,
            foreign_rate_ann=0.015,
        )
        spots = np.array([0.98, 1.12, 1.28])
        variances = np.array([0.01, 0.025, 0.08])
        strike = 1.15
        tau = 3.5

        cond_calls = model.conditional_option_price(
            spot=spots,
            variance=variances,
            strike=strike,
            remaining_maturity_yrs=tau,
            option_type="call",
            notional=10_000.0,
        )
        for s_val, v_val, got in zip(spots, variances, cond_calls, strict=True):
            ref = 10_000.0 * _lewis_albrecher_reference_call(
                spot=float(s_val),
                strike=strike,
                maturity_yrs=tau,
                v0=float(v_val),
                kappa=1.2,
                theta=0.03,
                sigma_v=0.45,
                rho=-0.55,
                r_dom=0.04,
                r_for=0.015,
            )
            self.assertAlmostEqual(float(got), ref, places=2)

    @pytest.mark.slow
    def test_andersen_case_i_mc_and_portfolio_martingale_convergence(self) -> None:
        """Verify Heston MC simulation & Portfolio valuation on Andersen Case I."""
        model = HestonFXModel(
            spot_fx=100.0,
            v_0=0.04,
            kappa_ann=0.5,
            theta_ann=0.04,
            sigma_v_ann=1.0,
            rho=-0.9,
            domestic_rate_ann=0.0,
            foreign_rate_ann=0.0,
        )
        maturity = 10.0
        strike = 100.0
        ref_call = 13.08467014

        _, _, _, fx_spot = model.simulate_paths(
            maturity_yrs=maturity,
            n_paths=8000,
            n_steps=200,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        payoffs = np.maximum(fx_spot[:, -1] - strike, 0.0)
        mc_price = float(np.mean(payoffs))
        mc_se = float(np.std(payoffs, ddof=1) / np.sqrt(len(payoffs)))
        assert_mc_within_bounds(
            mc_price=mc_price,
            mc_std_err=mc_se,
            benchmark_price=ref_call,
            num_std=3.5,
            relative_tol=0.03,
        )

        # Portfolio conditional valuation preserves martingale property E[V(t)] = V(0)
        # under fine Full-Truncation Euler stepping (Andersen 2008 Case I).
        trade = FXEuropeanOptionTrade(
            trade_id="andersen_case1_atm",
            notional=1.0,
            strike_fx=strike,
            maturity_yrs=maturity,
            option_type=OptionType.CALL,
        )
        portfolio = Portfolio(trades=[trade])
        exp_coarse = simulate_portfolio_exposure(
            portfolio=portfolio,
            fx_model=model,
            maturity_yrs=maturity,
            n_steps=20,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=7,
        )
        exp_fine = simulate_portfolio_exposure(
            portfolio=portfolio,
            fx_model=model,
            maturity_yrs=maturity,
            n_steps=200,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=7,
        )
        self.assertAlmostEqual(float(exp_fine.net_mtm[0, 0]), ref_call, places=5)
        coarse_err = abs(float(np.mean(exp_coarse.net_mtm[:, -1])) - ref_call)
        mean_terminal = float(np.mean(exp_fine.net_mtm[:, -1]))
        se_terminal = float(np.std(exp_fine.net_mtm[:, -1], ddof=1) / np.sqrt(2000))
        self.assertLess(abs(mean_terminal - ref_call), coarse_err)
        assert_mc_within_bounds(
            mc_price=mean_terminal,
            mc_std_err=se_terminal,
            benchmark_price=ref_call,
            num_std=3.5,
            relative_tol=0.05,
        )
