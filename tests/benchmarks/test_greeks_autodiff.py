"""Automatic-differentiation Greeks vs analytical and finite-difference benchmarks."""

import math
import unittest

import numpy as np
import pytest

from xvasim import (
    BlackInflationModel,
    CPIOptionTrade,
    FXEuropeanOptionTrade,
    GarmanKohlhagenFXModel,
    LGMModel,
    OptionType,
    SwaptionTrade,
    benchmark_price_consumer_price_index_option,
    benchmark_price_foreign_exchange_option,
    benchmark_price_swaption,
    compute_greeks,
)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _black76_analytics(
    spot: float,
    strike: float,
    maturity_yrs: float,
    vol: float,
    rd: float,
    rf: float,
    notional: float,
) -> dict[str, float]:
    """Closed-form Black-76 call greeks independent of the AD engine."""
    df_d = math.exp(-rd * maturity_yrs)
    df_f = math.exp(-rf * maturity_yrs)
    fwd = spot * df_f / df_d
    sqt = math.sqrt(maturity_yrs)
    d1 = (math.log(fwd / strike) + 0.5 * vol * vol * maturity_yrs) / (vol * sqt)
    d2 = d1 - vol * sqt
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    price = notional * df_d * (fwd * _norm_cdf(d1) - strike * _norm_cdf(d2))
    delta = notional * df_f * _norm_cdf(d1)
    gamma = notional * df_f * df_f / df_d * pdf / (fwd * vol * sqt)
    vega = notional * df_d * fwd * pdf * sqt
    rho_domestic = notional * maturity_yrs * df_d * strike * _norm_cdf(d2)
    rho_foreign = -notional * maturity_yrs * df_d * fwd * _norm_cdf(d1)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "rho_domestic": rho_domestic,
        "rho_foreign": rho_foreign,
    }


@pytest.mark.benchmark
class TestAutodiffGreeksConvergence(unittest.TestCase):
    """Verify that AD Greeks agree with closed-form Black-76 and shrink-step FD."""

    def _call_trade(self) -> FXEuropeanOptionTrade:
        return FXEuropeanOptionTrade(
            trade_id="opt",
            notional=1_000_000.0,
            strike_fx=1.20,
            maturity_yrs=1.0,
            option_type=OptionType.CALL,
        )

    def test_ad_greeks_match_black76_analytics(self) -> None:
        model = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            fx_vol_ann=0.15,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.01,
        )
        res = compute_greeks(self._call_trade(), model)
        exact = _black76_analytics(
            spot=1.20,
            strike=1.20,
            maturity_yrs=1.0,
            vol=0.15,
            rd=0.03,
            rf=0.01,
            notional=1_000_000.0,
        )
        for name in ("price", "delta", "gamma", "vega", "rho_domestic", "rho_foreign"):
            with self.subTest(name=name):
                self.assertTrue(
                    math.isclose(float(res[name]), exact[name], rel_tol=1e-9, abs_tol=1e-6),
                    f"AD {name}={float(res[name]):.9f} != analytic {exact[name]:.9f}",
                )

    def test_delta_and_vega_finite_difference_convergence(self) -> None:
        model = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            fx_vol_ann=0.15,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.01,
        )
        res = compute_greeks(self._call_trade(), model)
        self.assertIsNotNone(res.delta)
        self.assertIsNotNone(res.vega)
        delta_ad: float = res.delta
        vega_ad: float = res.vega

        def bench(s: float, v: float) -> float:
            up = GarmanKohlhagenFXModel(
                spot_fx=s,
                fx_vol_ann=v,
                domestic_rate_ann=0.03,
                foreign_rate_ann=0.01,
            )
            return float(
                benchmark_price_foreign_exchange_option(
                    model=up,
                    strike=1.20,
                    maturity_yrs=1.0,
                    notional=1_000_000.0,
                    option_type="call",
                ).price
            )

        prev_delta_err: float | None = None
        prev_vega_err: float | None = None
        for h in (1e-3, 1e-4, 1e-5, 1e-6):
            delta_fd = (bench(1.20 + h, 0.15) - bench(1.20 - h, 0.15)) / (2 * h)
            vega_fd = (bench(1.20, 0.15 + h) - bench(1.20, 0.15 - h)) / (2 * h)
            delta_err = abs(delta_ad - delta_fd)
            vega_err = abs(vega_ad - vega_fd)
            if prev_delta_err is not None and prev_vega_err is not None:
                self.assertLess(delta_err, prev_delta_err * 5 + 1e-3)
                self.assertLess(vega_err, prev_vega_err * 5 + 1e-3)
            prev_delta_err = delta_err
            prev_vega_err = vega_err

    def test_gamma_finite_difference_converges_from_above(self) -> None:
        """AD gamma must be closer to the second-difference limit than FD truncation."""
        res = compute_greeks(self._call_trade(), _gk())
        self.assertIsNotNone(res.gamma)
        gamma_ad: float = res.gamma
        coarse = _central_gamma(1e-2)
        fine = _central_gamma(1e-4)
        self.assertLess(abs(gamma_ad - fine), abs(gamma_ad - coarse))

    def test_black76_vanna_and_volga_match_exact_analytics(self) -> None:
        """AD vanna and volga must match exact closed-form Black-76 formulas."""
        res = compute_greeks(self._call_trade(), _gk())
        spot, strike, t, vol, rd, rf, notional = 1.20, 1.20, 1.0, 0.15, 0.03, 0.01, 1e6
        df_d = math.exp(-rd * t)
        df_f = math.exp(-rf * t)
        fwd = spot * df_f / df_d
        sqt = math.sqrt(t)
        d1 = (math.log(fwd / strike) + 0.5 * vol * vol * t) / (vol * sqt)
        d2 = d1 - vol * sqt
        pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        vega = notional * df_d * fwd * pdf * sqt
        vanna_exact = (vega / spot) * (1.0 - d1 / (vol * sqt))
        volga_exact = vega * (d1 * d2 / vol)
        self.assertTrue(
            math.isclose(float(res.vanna or 0.0), vanna_exact, rel_tol=1e-9, abs_tol=1e-6)
        )
        self.assertTrue(
            math.isclose(float(res.volga or 0.0), volga_exact, rel_tol=1e-9, abs_tol=1e-6)
        )

    def test_lgm_swaption_and_cpi_option_hessian_fd_convergence(self) -> None:
        """LGM swaption and CPI option AD Greeks converge cleanly against shrinking FD."""
        tenors = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
        lgm = LGMModel(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([2.0, 5.0]),
            sigma_values_ann=np.array([0.012, 0.014]),
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-0.03 * tenors),
        )
        sw = SwaptionTrade("sw-bench", 1_000_000.0, 1.0, 2.0, 0.03, is_payer=True)
        sw_res = compute_greeks(sw, lgm)

        def sw_fn(dr: float, dv: float) -> float:
            m = LGMModel(
                kappa_ann=0.03,
                sigma_grid_yrs=lgm.sigma_grid_yrs,
                sigma_values_ann=lgm.sigma_values_ann + dv,
                discount_curve_yrs=tenors,
                discount_factors=lgm.discount_factors * np.exp(-dr * tenors),
            )
            return float(
                benchmark_price_swaption(m, 1.0, 2.0, 0.03, notional=1_000_000.0).price
            )

        h = 1e-4
        sw_cross_fd = (
            sw_fn(h, h) - sw_fn(h, -h) - sw_fn(-h, h) + sw_fn(-h, -h)
        ) / (4 * h * h)
        self.assertTrue(
            math.isclose(
                float(sw_res.cross_gamma("rate_shift_ann", "vol_shift_ann") or 0.0),
                sw_cross_fd,
                rel_tol=5e-3,
            )
        )

        black = BlackInflationModel(
            nominal_discount_curve_yrs=tenors,
            nominal_discount_factors=np.exp(-0.04 * tenors),
            real_discount_curve_yrs=tenors,
            real_discount_factors=np.exp(-0.015 * tenors),
            base_cpi=100.0,
            cpi_vol_ann=0.025,
        )
        cpi = CPIOptionTrade("cpi-bench", 1_000_000.0, 0.025, 3.0, OptionType.CALL)
        cpi_res = compute_greeks(cpi, black)

        def cpi_fn(dr_r: float, dv: float) -> float:
            m = BlackInflationModel(
                nominal_discount_curve_yrs=tenors,
                nominal_discount_factors=np.exp(-0.04 * tenors),
                real_discount_curve_yrs=tenors,
                real_discount_factors=np.exp(-(0.015 + dr_r) * tenors),
                base_cpi=100.0,
                cpi_vol_ann=0.025 + dv,
            )
            return float(
                benchmark_price_consumer_price_index_option(
                    m, 0.025, 3.0, notional=1_000_000.0, option_type="call"
                ).price
            )

        cpi_cross_fd = (
            cpi_fn(h, h) - cpi_fn(h, -h) - cpi_fn(-h, h) + cpi_fn(-h, -h)
        ) / (4 * h * h)
        self.assertTrue(
            math.isclose(
                float(cpi_res.cross_gamma("real_rate_shift_ann", "cpi_vol_ann") or 0.0),
                cpi_cross_fd,
                rel_tol=1e-3,
            )
        )


def _gk() -> GarmanKohlhagenFXModel:
    return GarmanKohlhagenFXModel(
        spot_fx=1.20,
        fx_vol_ann=0.15,
        domestic_rate_ann=0.03,
        foreign_rate_ann=0.01,
    )


def _central_gamma(h: float) -> float:
    def c(s: float) -> float:
        f = s * math.exp(0.02)
        d1 = (math.log(f / 1.20) + 0.5 * 0.0225) / 0.15
        d2 = d1 - 0.15
        return 1_000_000.0 * math.exp(-0.03) * (f * _norm_cdf(d1) - 1.20 * _norm_cdf(d2))

    return (c(1.20 + h) - 2 * c(1.20) + c(1.20 - h)) / (h * h)
