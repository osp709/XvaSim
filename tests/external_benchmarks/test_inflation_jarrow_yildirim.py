"""External benchmarks: Jarrow-Yildirim (2003) and Mercurio (2005) inflation swaps.

References:
- Robert A. Jarrow and Yildiray Yildirim (2003), "Pricing Treasury Inflation
  Protected Securities and Related Derivatives Using an HJM Model", Journal of
  Financial and Quantitative Analysis, 38(2), 337-358.
- Fabio Mercurio (2005), "Pricing inflation-indexed derivatives", Quantitative
  Finance, 5(3), 289-302.
"""

import unittest

import numpy as np
import pytest

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim import (
    BlackInflationModel,
    HullWhite1FModel,
    JarrowYildirimModel,
    RandomSequenceType,
    benchmark_price_year_on_year_inflation_swap,
    benchmark_price_zero_coupon_inflation_swap,
    price_year_on_year_inflation_swap,
    price_zero_coupon_inflation_swap,
)


def _hw_b(a: float, t1: float, t2: float) -> float:
    """Hull-White B(t1, t2) factor = (1 - exp(-a*(t2 - t1))) / a."""
    if abs(a) < 1e-12:
        return t2 - t1
    return float((1.0 - np.exp(-a * (t2 - t1))) / a)


def _hw_integrated_b_sq(a: float, sigma: float, s: float, t: float, cap_t: float) -> float:
    """Closed-form integral int_s^t sigma^2 * B(u, cap_t)^2 du for constant HW params."""
    if t <= s:
        return 0.0
    if abs(a) < 1e-12:
        return float((sigma**2) * ((cap_t - s) ** 3 - (cap_t - t) ** 3) / 3.0)
    term1 = t - s
    term2 = -2.0 * (np.exp(-a * (cap_t - t)) - np.exp(-a * (cap_t - s))) / a
    term3 = (np.exp(-2.0 * a * (cap_t - t)) - np.exp(-2.0 * a * (cap_t - s))) / (2.0 * a)
    return float((sigma**2 / (a**2)) * (term1 + term2 + term3))


def _hw_integrated_b(a: float, s: float, t: float, cap_t: float) -> float:
    """Closed-form integral int_s^t B(u, cap_t) du for constant HW params."""
    if t <= s:
        return 0.0
    if abs(a) < 1e-12:
        return float(0.5 * ((cap_t - s) ** 2 - (cap_t - t) ** 2))
    return float(((t - s) - (np.exp(-a * (cap_t - t)) - np.exp(-a * (cap_t - s))) / a) / a)


@pytest.mark.benchmark
class TestInflationJarrowYildirimBenchmarks(unittest.TestCase):
    """Benchmark JY / Mercurio (2005) YoY convexity adjustment and MC convergence."""

    def test_mercurio_2005_yoy_convexity_adjustment_closed_form(self) -> None:
        """Verify JY YoY convexity adjustment against independent HW closed form."""
        tenors = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
        r_nom = 0.045
        r_real = 0.018
        nom_dfs = np.exp(-r_nom * tenors)
        real_dfs = np.exp(-r_real * tenors)

        a_n, sig_n = 0.05, 0.010
        a_r, sig_r = 0.05, 0.012
        sig_i = 0.015
        rho_nr, rho_ni, rho_ri = 0.40, 0.10, -0.25

        nom_hw = HullWhite1FModel(
            a_ann=a_n,
            sigma_ann=sig_n,
            discount_curve_yrs=tenors,
            discount_factors=nom_dfs,
        )
        real_hw = HullWhite1FModel(
            a_ann=a_r,
            sigma_ann=sig_r,
            discount_curve_yrs=tenors,
            discount_factors=real_dfs,
        )
        corr = np.array(
            [
                [1.0, rho_nr, rho_ni],
                [rho_nr, 1.0, rho_ri],
                [rho_ni, rho_ri, 1.0],
            ]
        )
        jy = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_hw,
            base_cpi=100.0,
            cpi_vol_ann=sig_i,
            correlation_matrix=corr,
        )

        # Compare against zero-convexity BlackInflationModel baseline
        black = BlackInflationModel(
            nominal_discount_curve_yrs=tenors,
            nominal_discount_factors=nom_dfs,
            real_discount_curve_yrs=tenors,
            real_discount_factors=real_dfs,
            base_cpi=100.0,
            cpi_vol_ann=sig_i,
        )

        pay_times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        jy_res = benchmark_price_year_on_year_inflation_swap(
            model=jy,
            fixed_rate_ann=0.025,
            payment_times_yrs=pay_times,
            notional=10_000.0,
            is_payer=True,
        )
        black_res = benchmark_price_year_on_year_inflation_swap(
            model=black,
            fixed_rate_ann=0.025,
            payment_times_yrs=pay_times,
            notional=10_000.0,
            is_payer=True,
        )

        # More negative real-rate/CPI correlation strictly increases fair YoY rate
        corr_pos = np.array(
            [
                [1.0, rho_nr, rho_ni],
                [rho_nr, 1.0, +0.50],
                [rho_ni, +0.50, 1.0],
            ]
        )
        jy_pos = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_hw,
            base_cpi=100.0,
            cpi_vol_ann=sig_i,
            correlation_matrix=corr_pos,
        )
        jy_pos_res = benchmark_price_year_on_year_inflation_swap(
            model=jy_pos,
            fixed_rate_ann=0.025,
            payment_times_yrs=pay_times,
            notional=10_000.0,
            is_payer=True,
        )
        self.assertGreater(float(jy_res["fair_swap_rate"]), float(jy_pos_res["fair_swap_rate"]))

        # Independent closed-form Mercurio (2005) calculation
        prev_t = 0.0
        sum_float_pv = 0.0
        sum_weights = 0.0
        for curr_t in pay_times:
            dt = float(curr_t - prev_t)
            naive_ratio = float(np.exp((r_nom - r_real) * dt))
            lam_end = _hw_integrated_b_sq(a_r, sig_r, 0.0, float(curr_t), float(curr_t))
            lam_start = _hw_integrated_b_sq(a_r, sig_r, 0.0, prev_t, prev_t)
            var_cond = _hw_integrated_b_sq(a_r, sig_r, prev_t, float(curr_t), float(curr_t))
            cov_ri = sig_i * sig_r * rho_ri * _hw_integrated_b(a_r, prev_t, float(curr_t), float(curr_t))
            adj = float(np.exp(-0.5 * lam_end + 0.5 * lam_start + 0.5 * var_cond - cov_ri))

            p_nom = float(np.exp(-r_nom * curr_t))
            sum_float_pv += p_nom * (naive_ratio * adj - 1.0)
            sum_weights += dt * p_nom
            prev_t = float(curr_t)

        expected_fair_rate = sum_float_pv / sum_weights
        self.assertAlmostEqual(float(jy_res["fair_swap_rate"]), expected_fair_rate, places=6)

        # Deterministic limit (zero real vol) collapses to Black unadjusted fair rate
        real_zero = HullWhite1FModel(
            a_ann=a_r,
            sigma_ann=0.0,
            discount_curve_yrs=tenors,
            discount_factors=real_dfs,
        )
        jy_zero = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_zero,
            base_cpi=100.0,
            cpi_vol_ann=sig_i,
            correlation_matrix=np.eye(3),
        )
        jy_zero_res = benchmark_price_year_on_year_inflation_swap(
            model=jy_zero,
            fixed_rate_ann=0.025,
            payment_times_yrs=pay_times,
            notional=10_000.0,
            is_payer=True,
        )
        self.assertAlmostEqual(
            float(jy_zero_res["fair_swap_rate"]),
            float(black_res["fair_swap_rate"]),
            places=8,
        )

    def test_jarrow_yildirim_zcis_and_yoy_mc_convergence(self) -> None:
        """Verify JarrowYildirimModel MC converges to analytical ZCIS and YoY prices."""
        tenors = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
        nom_dfs = np.exp(-0.04 * tenors)
        real_dfs = np.exp(-0.015 * tenors)

        nom_hw = HullWhite1FModel(
            a_ann=0.05,
            sigma_ann=0.008,
            discount_curve_yrs=tenors,
            discount_factors=nom_dfs,
        )
        real_hw = HullWhite1FModel(
            a_ann=0.05,
            sigma_ann=0.009,
            discount_curve_yrs=tenors,
            discount_factors=real_dfs,
        )
        corr = np.array(
            [
                [1.0, 0.3, 0.1],
                [0.3, 1.0, -0.2],
                [0.1, -0.2, 1.0],
            ]
        )
        jy = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_hw,
            base_cpi=100.0,
            cpi_vol_ann=0.015,
            correlation_matrix=corr,
        )

        zcis_mc = price_zero_coupon_inflation_swap(
            model=jy,
            strike_rate_ann=0.025,
            maturity_yrs=5.0,
            notional=10_000.0,
            is_payer=True,
            n_paths=1500,
            n_steps=60,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        zcis_bench = benchmark_price_zero_coupon_inflation_swap(
            model=jy,
            strike_rate_ann=0.025,
            maturity_yrs=5.0,
            notional=10_000.0,
            is_payer=True,
        )
        assert_mc_within_bounds(
            float(zcis_mc["price"]),
            float(zcis_mc["std_error"]),
            float(zcis_bench["price"]),
            num_std=3.5,
        )

        yoy_mc = price_year_on_year_inflation_swap(
            model=jy,
            fixed_rate_ann=0.025,
            payment_times_yrs=[1.0, 2.0, 3.0, 4.0, 5.0],
            notional=10_000.0,
            is_payer=True,
            n_paths=1500,
            n_steps_per_year=12,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            float(yoy_mc["price"]),
            float(yoy_mc["std_error"]),
            float(yoy_mc["analytical_benchmark_price"]),
            num_std=3.5,
        )
