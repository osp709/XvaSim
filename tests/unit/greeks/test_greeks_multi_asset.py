"""Unit tests for full-Hessian cross-gamma AD and IR / Inflation Greeks."""

import math
import typing
import unittest

import numpy as np

from xvasim import (
    BlackInflationModel,
    CIRInterestRateModel,
    CPIOptionTrade,
    ForwardRateAgreementTrade,
    HullWhite1FModel,
    InterestRateSwapTrade,
    JarrowYildirimModel,
    LGMModel,
    OptionType,
    SwaptionTrade,
    TwoFactorLGM,
    VasicekModel,
    YearOnYearInflationSwapTrade,
    ZeroCouponInflationSwapTrade,
    benchmark_price_consumer_price_index_option,
    benchmark_price_forward_rate_agreement,
    benchmark_price_interest_rate_swap,
    benchmark_price_swaption,
    benchmark_price_year_on_year_inflation_swap,
    benchmark_price_zero_coupon_inflation_swap,
    compute_greeks,
)
from xvasim.greeks import (
    Dual,
    Dual2,
    _dual_cumsum_exclusive,
    _dual_slice,
    _inflation_nominal_df,
    _inflation_real_df,
    _run_forward_ad,
    dual_exp,
    dual_log,
    dual_mean,
    dual_norm_cdf,
    dual_relu,
)
from xvasim.models.base import FXModel, InflationModel


def _lgm_model(
    *,
    kappa_ann: float = 0.03,
    sigma_ann: float = 0.012,
    rate_ann: float = 0.03,
) -> LGMModel:
    tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0], dtype=np.float64)
    return LGMModel(
        kappa_ann=kappa_ann,
        sigma_grid_yrs=np.array([2.0, 10.0], dtype=np.float64),
        sigma_values_ann=np.array([sigma_ann, sigma_ann * 1.1], dtype=np.float64),
        discount_curve_yrs=tenors,
        discount_factors=np.exp(-rate_ann * tenors),
    )


def _black_inflation_model(
    *,
    r_nom: float = 0.04,
    r_real: float = 0.015,
    cpi_vol: float = 0.025,
) -> BlackInflationModel:
    tenors = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 10.0], dtype=np.float64)
    return BlackInflationModel(
        nominal_discount_curve_yrs=tenors,
        nominal_discount_factors=np.exp(-r_nom * tenors),
        real_discount_curve_yrs=tenors,
        real_discount_factors=np.exp(-r_real * tenors),
        base_cpi=100.0,
        cpi_vol_ann=cpi_vol,
    )


def _jy_inflation_model(
    *,
    use_lgm: bool = True,
    cpi_vol: float = 0.025,
    r_nom_shift: float = 0.0,
    r_real_shift: float = 0.0,
    rho_ri: float = -0.3,
) -> JarrowYildirimModel:
    tenors = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 10.0], dtype=np.float64)
    if use_lgm:
        nom_ir = LGMModel(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([2.0, 10.0]),
            sigma_values_ann=np.array([0.008, 0.009]),
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-(0.04 + r_nom_shift) * tenors),
        )
        real_ir = LGMModel(
            kappa_ann=0.04,
            sigma_grid_yrs=np.array([2.0, 10.0]),
            sigma_values_ann=np.array([0.006, 0.007]),
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-(0.015 + r_real_shift) * tenors),
        )
    else:
        nom_ir = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.008,
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-(0.04 + r_nom_shift) * tenors),
        )
        real_ir = HullWhite1FModel(
            a_ann=0.04,
            sigma_ann=0.006,
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-(0.015 + r_real_shift) * tenors),
        )
    corr = np.array(
        [
            [1.0, 0.25, 0.15],
            [0.25, 1.0, rho_ri],
            [0.15, rho_ri, 1.0],
        ],
        dtype=np.float64,
    )
    return JarrowYildirimModel(
        nominal_ir_model=nom_ir,
        real_ir_model=real_ir,
        base_cpi=100.0,
        cpi_vol_ann=cpi_vol,
        correlation_matrix=corr,
    )


class TestFullHessianDual2(unittest.TestCase):
    def test_full_hessian_product_and_cross_derivative(self) -> None:
        x = Dual2(3.0, np.array([1.0, 0.0]), np.zeros((2, 2)))
        y = Dual2(2.0, np.array([0.0, 1.0]), np.zeros((2, 2)))
        self.assertTrue(x.is_full_hessian)
        f = x * x * y + dual_exp(x * y)
        # f(x, y) = x^2 y + exp(xy)
        # d2f/dx2 = 2y + y^2 exp(xy), d2f/dxdy = 2x + (1 + xy) exp(xy)
        exy = math.exp(6.0)
        self.assertAlmostEqual(float(f.h[0, 0]), 4.0 + 4.0 * exy, places=8)
        self.assertAlmostEqual(float(f.h[1, 1]), 9.0 * exy, places=8)
        self.assertAlmostEqual(float(f.h[0, 1]), 6.0 + 7.0 * exy, places=8)
        self.assertAlmostEqual(float(f.h[1, 0]), float(f.h[0, 1]), places=12)

    def test_dual_and_diag_dual2_promotion_to_full_hessian(self) -> None:
        x_full = Dual2(2.0, np.array([1.0, 0.0]), np.zeros((2, 2)))
        y_d1 = Dual(5.0, np.array([0.0, 1.0]))
        y_diag = Dual2(5.0, np.array([0.0, 1.0]), np.array([0.0, 3.0]))
        p1 = x_full * y_d1
        p2 = x_full + y_diag
        self.assertTrue(p1.is_full_hessian)
        self.assertTrue(p2.is_full_hessian)
        self.assertAlmostEqual(float(p1.h[0, 1]), 1.0, places=12)
        self.assertAlmostEqual(float(p2.h[1, 1]), 3.0, places=12)

    def test_vectorized_full_hessian_log_norm_cdf_and_mean(self) -> None:
        x = Dual2(
            np.array([1.2, 1.8]),
            np.array([[1.0, 0.0], [1.0, 0.0]]),
            np.zeros((2, 2, 2)),
        )
        y = Dual2(
            np.array([0.4, 0.6]),
            np.array([[0.0, 1.0], [0.0, 1.0]]),
            np.zeros((2, 2, 2)),
        )
        out = typing.cast(Dual2, dual_mean(dual_norm_cdf(dual_log(x) * y), axis=0))
        self.assertEqual(out.h.shape, (2, 2))
        self.assertAlmostEqual(float(out.h[0, 1]), float(out.h[1, 0]), places=12)


class TestTradeValidationAndErrorPaths(unittest.TestCase):
    def test_trade_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            ForwardRateAgreementTrade("", 1.0, 0.03, 0.5, 1.0)
        with self.assertRaises(ValueError):
            ForwardRateAgreementTrade("fra", float("nan"), 0.03, 0.5, 1.0)
        with self.assertRaises(ValueError):
            ForwardRateAgreementTrade("fra", 1.0, float("inf"), 0.5, 1.0)
        with self.assertRaises(ValueError):
            ForwardRateAgreementTrade("fra", 1.0, 0.03, -0.1, 1.0)
        with self.assertRaises(ValueError):
            ForwardRateAgreementTrade("fra", 1.0, 0.03, 1.0, 1.0)
        with self.assertRaises(ValueError):
            InterestRateSwapTrade("irs", 1.0, float("nan"), tenor_yrs=2.0)
        with self.assertRaises(ValueError):
            SwaptionTrade("sw", 1.0, -0.5, 2.0, 0.03)
        with self.assertRaises(ValueError):
            SwaptionTrade("sw", 1.0, 1.0, 0.0, 0.03)
        with self.assertRaises(ValueError):
            SwaptionTrade("sw", 1.0, 1.0, 2.0, 0.03, pay_freq_yrs=0.0)
        with self.assertRaises(ValueError):
            SwaptionTrade("sw", 1.0, 1.0, 2.0, float("nan"))
        with self.assertRaises(ValueError):
            ZeroCouponInflationSwapTrade("zc", 1.0, -1.0, 2.0)
        with self.assertRaises(ValueError):
            ZeroCouponInflationSwapTrade("zc", 1.0, 0.02, 0.0)
        with self.assertRaises(ValueError):
            YearOnYearInflationSwapTrade("yoy", 1.0, float("nan"), [1.0, 2.0])
        with self.assertRaises(ValueError):
            YearOnYearInflationSwapTrade("yoy", 1.0, 0.02, [])
        with self.assertRaises(ValueError):
            CPIOptionTrade("cpi", 1.0, -1.5, 2.0)
        with self.assertRaises(ValueError):
            CPIOptionTrade("cpi", 1.0, 0.02, 0.0)

    def test_mismatched_model_and_mc_rejections(self) -> None:
        lgm = _lgm_model()
        hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=lgm.discount_curve_yrs,
            discount_factors=lgm.discount_factors,
        )
        black = _black_inflation_model()
        jy = _jy_inflation_model()
        fra = ForwardRateAgreementTrade("fra", 1e6, 0.03, 0.5, 1.0)
        sw = SwaptionTrade("sw", 1e6, 1.0, 2.0, 0.03)
        zc = ZeroCouponInflationSwapTrade("zc", 1e6, 0.025, 3.0)

        with self.assertRaises(TypeError):
            compute_greeks(fra, black)
        with self.assertRaises(TypeError):
            compute_greeks(fra, typing.cast(typing.Any, 123))
        with self.assertRaises(NotImplementedError):
            compute_greeks(fra, lgm, method="monte_carlo")
        with self.assertRaises(NotImplementedError):
            compute_greeks(sw, hw)
        with self.assertRaises(TypeError):
            compute_greeks(zc, lgm)
        with self.assertRaises(NotImplementedError):
            compute_greeks(zc, jy, method="monte_carlo")

        from xvasim.models.base import InflationModel

        class DummyInflation(InflationModel):
            model_name = "dummy_inf"
            base_cpi = 100.0
            cpi_vol_ann = 0.02

            def forward_cpi(self, maturity_yrs: float) -> float:
                return 100.0

            def zero_coupon_inflation_swap_rate(self, maturity_yrs: float) -> float:
                return 0.0

            def simulate_paths(
                self,
                maturity_yrs: float,
                n_paths: int,
                n_steps: int,
                rng: typing.Any = None,
                random_type: typing.Any = "pseudo",
                seed: int | None = None,
                scramble: bool = True,
            ) -> typing.Any:
                return None

        with self.assertRaises(TypeError):
            compute_greeks(zc, DummyInflation())


class TestInterestRateGreeks(unittest.TestCase):
    def test_fra_greeks_lgm_and_hull_white(self) -> None:
        lgm = _lgm_model()
        for is_payer in (True, False):
            fra = ForwardRateAgreementTrade("fra", 1_000_000.0, 0.028, 0.5, 1.5, is_payer)
            res = compute_greeks(fra, lgm)
            bench = float(
                benchmark_price_forward_rate_agreement(
                    lgm, 0.028, 0.5, 1.5, notional=1_000_000.0, is_payer=is_payer
                ).price
            )
            self.assertAlmostEqual(res.price, bench, places=8)
            h = 1e-5
            tenors = lgm.discount_curve_yrs

            def shifted_price(
                dr: float,
                pay: bool = is_payer,
                t_grid: np.ndarray = tenors,
            ) -> float:
                bumped = LGMModel(
                    kappa_ann=lgm.kappa_ann,
                    sigma_grid_yrs=lgm.sigma_grid_yrs,
                    sigma_values_ann=lgm.sigma_values_ann,
                    discount_curve_yrs=t_grid,
                    discount_factors=lgm.discount_factors * np.exp(-dr * t_grid),
                )
                return float(
                    benchmark_price_forward_rate_agreement(
                        bumped, 0.028, 0.5, 1.5, notional=1_000_000.0, is_payer=pay
                    ).price
                )

            rho_fd = (shifted_price(h) - shifted_price(-h)) / (2 * h)
            h2 = 1e-4
            conv_fd = (
                shifted_price(h2) - 2 * shifted_price(0.0) + shifted_price(-h2)
            ) / (h2 * h2)
            self.assertIsNotNone(res.rho)
            self.assertIsNotNone(res.convexity)
            self.assertAlmostEqual(float(res.rho or 0.0), rho_fd, places=2)
            self.assertTrue(
                math.isclose(
                    float(res.convexity or 0.0), conv_fd, rel_tol=1e-5, abs_tol=1e-2
                )
            )

    def test_irs_greeks_and_convexity_with_lgm_params_and_two_factor(self) -> None:
        lgm = _lgm_model()
        tf = TwoFactorLGM(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([2.0, 10.0]),
            sigma_values_ann=np.array([[0.008, 0.009], [0.006, 0.007]]),
            discount_curve_yrs=lgm.discount_curve_yrs,
            discount_factors=lgm.discount_factors,
        )
        irs = InterestRateSwapTrade(
            "irs-1",
            notional=1_000_000.0,
            fixed_rate_ann=0.029,
            tenor_yrs=3.0,
            pay_freq_yrs=0.5,
            spread_ann=0.001,
            is_payer=False,
        )
        res_params = compute_greeks(irs, lgm.params)
        res_tf = compute_greeks(irs, tf)
        bench = float(
            benchmark_price_interest_rate_swap(
                lgm,
                0.029,
                tenor_yrs=3.0,
                pay_freq_yrs=0.5,
                notional=1_000_000.0,
                spread_ann=0.001,
                is_payer=False,
            ).price
        )
        self.assertAlmostEqual(res_params.price, bench, places=8)
        self.assertAlmostEqual(res_tf.price, bench, places=8)
        self.assertAlmostEqual(
            float(res_params.rho or 0.0), float(res_tf.rho or 0.0), places=6
        )
        self.assertAlmostEqual(
            float(res_params.convexity or 0.0),
            float(res_tf.convexity or 0.0),
            places=4,
        )

    def test_vasicek_and_cir_short_rate_seed_greeks(self) -> None:
        vas = VasicekModel(kappa_ann=0.15, theta_ann=0.035, sigma_ann=0.015, r0_ann=0.025)
        cir = CIRInterestRateModel(
            kappa_ann=0.20, theta_ann=0.035, sigma_ann=0.06, r0_ann=0.025
        )
        irs = InterestRateSwapTrade(
            "irs-sr",
            notional=1_000_000.0,
            fixed_rate_ann=0.03,
            payment_times_yrs=[0.5, 1.5, 2.5],
            is_payer=True,
        )
        for model_cls, model in ((VasicekModel, vas), (CIRInterestRateModel, cir)):
            res = compute_greeks(irs, model)
            bench = float(
                benchmark_price_interest_rate_swap(
                    model,
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            self.assertAlmostEqual(res.price, bench, places=8)
            h = 1e-5
            p_up = float(
                benchmark_price_interest_rate_swap(
                    model_cls(
                        kappa_ann=model.kappa_ann,
                        theta_ann=model.theta_ann,
                        sigma_ann=model.sigma_ann,
                        r0_ann=model.r0_ann + h,
                    ),
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            p_dn = float(
                benchmark_price_interest_rate_swap(
                    model_cls(
                        kappa_ann=model.kappa_ann,
                        theta_ann=model.theta_ann,
                        sigma_ann=model.sigma_ann,
                        r0_ann=model.r0_ann - h,
                    ),
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            dr0_fd = (p_up - p_dn) / (2 * h)
            d2_r0_fd = (p_up - 2 * bench + p_dn) / (h * h)
            self.assertAlmostEqual(
                float(res.sensitivities["r0_ann"]), dr0_fd, delta=1e-1
            )
            self.assertAlmostEqual(
                float(res.cross_gamma("r0_ann", "r0_ann") or 0.0), d2_r0_fd, delta=10.0
            )
            # Cross-gamma r0 x kappa
            k_up_r_up = float(
                benchmark_price_interest_rate_swap(
                    model_cls(
                        kappa_ann=model.kappa_ann + h,
                        theta_ann=model.theta_ann,
                        sigma_ann=model.sigma_ann,
                        r0_ann=model.r0_ann + h,
                    ),
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            k_up_r_dn = float(
                benchmark_price_interest_rate_swap(
                    model_cls(
                        kappa_ann=model.kappa_ann + h,
                        theta_ann=model.theta_ann,
                        sigma_ann=model.sigma_ann,
                        r0_ann=model.r0_ann - h,
                    ),
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            k_dn_r_up = float(
                benchmark_price_interest_rate_swap(
                    model_cls(
                        kappa_ann=model.kappa_ann - h,
                        theta_ann=model.theta_ann,
                        sigma_ann=model.sigma_ann,
                        r0_ann=model.r0_ann + h,
                    ),
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            k_dn_r_dn = float(
                benchmark_price_interest_rate_swap(
                    model_cls(
                        kappa_ann=model.kappa_ann - h,
                        theta_ann=model.theta_ann,
                        sigma_ann=model.sigma_ann,
                        r0_ann=model.r0_ann - h,
                    ),
                    0.03,
                    payment_times_yrs=[0.5, 1.5, 2.5],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            cross_fd = (k_up_r_up - k_up_r_dn - k_dn_r_up + k_dn_r_dn) / (4 * h * h)
            self.assertAlmostEqual(
                float(res.cross_gamma("r0_ann", "kappa_ann") or 0.0),
                cross_fd,
                delta=10.0,
            )

    def test_swaption_greeks_boundary_and_cross_gamma(self) -> None:
        lgm = _lgm_model()
        sw = SwaptionTrade(
            "sw-1",
            notional=1_000_000.0,
            expiry_yrs=1.0,
            swap_tenor_yrs=3.0,
            fixed_rate_ann=0.03,
            pay_freq_yrs=0.5,
            is_payer=True,
        )
        res = compute_greeks(sw, lgm)
        bench = float(
            benchmark_price_swaption(
                lgm, 1.0, 3.0, 0.03, pay_freq_yrs=0.5, notional=1_000_000.0, is_payer=True
            ).price
        )
        self.assertTrue(math.isclose(res.price, bench, rel_tol=1e-9, abs_tol=1e-6))

        tenors = lgm.discount_curve_yrs

        def sw_price(dr: float, dv: float, dk: float = 0.0) -> float:
            bumped = LGMModel(
                kappa_ann=lgm.kappa_ann + dk,
                sigma_grid_yrs=lgm.sigma_grid_yrs,
                sigma_values_ann=lgm.sigma_values_ann + dv,
                discount_curve_yrs=tenors,
                discount_factors=lgm.discount_factors * np.exp(-dr * tenors),
            )
            return float(
                benchmark_price_swaption(
                    bumped,
                    1.0,
                    3.0,
                    0.03,
                    pay_freq_yrs=0.5,
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )

        hr, hv, hk = 1e-5, 1e-5, 1e-5
        rho_fd = (sw_price(hr, 0.0) - sw_price(-hr, 0.0)) / (2 * hr)
        vega_fd = (sw_price(0.0, hv) - sw_price(0.0, -hv)) / (2 * hv)
        dk_fd = (sw_price(0.0, 0.0, hk) - sw_price(0.0, 0.0, -hk)) / (2 * hk)
        conv_fd = (sw_price(hr, 0.0) - 2 * bench + sw_price(-hr, 0.0)) / (hr * hr)
        volga_fd = (sw_price(0.0, hv) - 2 * bench + sw_price(0.0, -hv)) / (hv * hv)
        cross_rv_fd = (
            sw_price(hr, hv) - sw_price(hr, -hv) - sw_price(-hr, hv) + sw_price(-hr, -hv)
        ) / (4 * hr * hv)

        self.assertTrue(math.isclose(float(res.rho or 0.0), rho_fd, rel_tol=1e-4))
        self.assertTrue(math.isclose(float(res.vega or 0.0), vega_fd, rel_tol=1e-4))
        self.assertTrue(
            math.isclose(float(res.sensitivities["kappa_ann"]), dk_fd, rel_tol=1e-4)
        )
        self.assertTrue(
            math.isclose(float(res.convexity or 0.0), conv_fd, rel_tol=2e-3)
        )
        self.assertTrue(math.isclose(float(res.volga or 0.0), volga_fd, rel_tol=5e-3))
        self.assertTrue(
            math.isclose(
                float(res.cross_gamma("rate_shift_ann", "vol_shift_ann") or 0.0),
                cross_rv_fd,
                rel_tol=5e-3,
            )
        )

    def test_swaption_edge_cases_zero_expiry_zero_vol_and_deep_itm(self) -> None:
        lgm = _lgm_model()
        sw_zero_exp = SwaptionTrade("sw0", 1_000.0, 0.0, 2.0, 0.02, is_payer=True)
        res0 = compute_greeks(sw_zero_exp, lgm)
        self.assertAlmostEqual(
            res0.price,
            float(
                benchmark_price_swaption(lgm, 0.0, 2.0, 0.02, notional=1_000.0).price
            ),
            places=8,
        )
        sw_zero_exp_otm = SwaptionTrade("sw0-otm", 1_000.0, 0.0, 2.0, 0.15, is_payer=True)
        self.assertAlmostEqual(compute_greeks(sw_zero_exp_otm, lgm).price, 0.0, places=10)

        lgm_zero_vol = _lgm_model(sigma_ann=0.0)
        sw_zv = SwaptionTrade("swzv", 1_000.0, 1.0, 2.0, 0.02, is_payer=False)
        res_zv = compute_greeks(sw_zv, lgm_zero_vol)
        self.assertAlmostEqual(
            res_zv.price,
            float(
                benchmark_price_swaption(
                    lgm_zero_vol, 1.0, 2.0, 0.02, notional=1_000.0, is_payer=False
                ).price
            ),
            places=8,
        )
        sw_deep_otm = SwaptionTrade("swdotm", 1_000.0, 1.0, 2.0, 0.50, is_payer=True)
        self.assertAlmostEqual(compute_greeks(sw_deep_otm, lgm).price, 0.0, places=8)


class TestInflationGreeks(unittest.TestCase):
    def test_zcis_greeks_black_and_jy_and_mc(self) -> None:
        black = _black_inflation_model()
        jy = _jy_inflation_model()
        zc = ZeroCouponInflationSwapTrade("zc-1", 1_000_000.0, 0.022, 3.0, is_payer=True)

        for model in (black, jy):
            res = compute_greeks(zc, model)
            bench = float(
                benchmark_price_zero_coupon_inflation_swap(
                    model, 0.022, 3.0, notional=1_000_000.0, is_payer=True
                ).price
            )
            self.assertAlmostEqual(res.price, bench, places=6)
            self.assertAlmostEqual(float(res.vega or 0.0), 0.0, places=9)
            self.assertIsNotNone(res.rho_nominal)
            self.assertIsNotNone(res.rho_real)

        # Finite-difference check on Black model
        h = 1e-5
        p_nom_up = float(
            benchmark_price_zero_coupon_inflation_swap(
                _black_inflation_model(r_nom=0.04 + h), 0.022, 3.0, notional=1_000_000.0
            ).price
        )
        p_nom_dn = float(
            benchmark_price_zero_coupon_inflation_swap(
                _black_inflation_model(r_nom=0.04 - h), 0.022, 3.0, notional=1_000_000.0
            ).price
        )
        res_b = compute_greeks(zc, black)
        self.assertAlmostEqual(
            float(res_b.rho_nominal or 0.0), (p_nom_up - p_nom_dn) / (2 * h), places=1
        )

        # Pathwise MC on Black model
        mc = compute_greeks(zc, black, method="monte_carlo", n_paths=16_384, seed=42)
        self.assertIsNotNone(mc.std_error)
        self.assertAlmostEqual(mc.price / res_b.price, 1.0, delta=5e-3)
        self.assertAlmostEqual(
            float(mc.rho_nominal or 0.0) / float(res_b.rho_nominal or 1.0),
            1.0,
            delta=5e-3,
        )

    def test_yoy_inflation_swap_black_and_jy_and_mc(self) -> None:
        black = _black_inflation_model()
        jy_lgm = _jy_inflation_model(use_lgm=True, rho_ri=-0.4)
        jy_hw = _jy_inflation_model(use_lgm=False, rho_ri=-0.4)
        yoy = YearOnYearInflationSwapTrade(
            "yoy-1", 1_000_000.0, 0.022, [1.0, 2.0, 3.0], is_payer=True
        )

        res_black = compute_greeks(yoy, black)
        self.assertAlmostEqual(
            res_black.price,
            float(
                benchmark_price_year_on_year_inflation_swap(
                    black, 0.022, [1.0, 2.0, 3.0], notional=1_000_000.0, is_payer=True
                ).price
            ),
            places=6,
        )
        self.assertAlmostEqual(float(res_black.vega or 0.0), 0.0, places=9)

        mc_black = compute_greeks(
            yoy, black, method="monte_carlo", n_paths=16_384, seed=42
        )
        self.assertAlmostEqual(mc_black.price / res_black.price, 1.0, delta=5e-3)

        for jy in (jy_lgm, jy_hw):
            res_jy = compute_greeks(yoy, jy)
            bench_jy = float(
                benchmark_price_year_on_year_inflation_swap(
                    jy, 0.022, [1.0, 2.0, 3.0], notional=1_000_000.0, is_payer=True
                ).price
            )
            self.assertAlmostEqual(res_jy.price, bench_jy, places=6)
            # JY convexity adjustment depends on cpi_vol_ann when rho_rI != 0
            self.assertNotAlmostEqual(float(res_jy.vega or 0.0), 0.0, places=2)

            h = 1e-5
            p_v_up = float(
                benchmark_price_year_on_year_inflation_swap(
                    _jy_inflation_model(
                        use_lgm=(jy is jy_lgm), cpi_vol=0.025 + h, rho_ri=-0.4
                    ),
                    0.022,
                    [1.0, 2.0, 3.0],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            p_v_dn = float(
                benchmark_price_year_on_year_inflation_swap(
                    _jy_inflation_model(
                        use_lgm=(jy is jy_lgm), cpi_vol=0.025 - h, rho_ri=-0.4
                    ),
                    0.022,
                    [1.0, 2.0, 3.0],
                    notional=1_000_000.0,
                    is_payer=True,
                ).price
            )
            self.assertAlmostEqual(
                float(res_jy.vega or 0.0), (p_v_up - p_v_dn) / (2 * h), delta=1e-1
            )

    def test_cpi_option_greeks_black_jy_and_cross_gamma(self) -> None:
        black = _black_inflation_model()
        jy = _jy_inflation_model(use_lgm=True)
        for opt_type in (OptionType.CALL, OptionType.PUT):
            opt = CPIOptionTrade("cpi-1", 1_000_000.0, 0.025, 3.0, opt_type)
            for model in (black, jy):
                res = compute_greeks(opt, model)
                bench = float(
                    benchmark_price_consumer_price_index_option(
                        model, 0.025, 3.0, notional=1_000_000.0, option_type=opt_type
                    ).price
                )
                self.assertAlmostEqual(res.price, bench, places=6)
                self.assertGreater(float(res.vega or 0.0), 0.0)
                self.assertIsNotNone(
                    res.cross_gamma("nominal_rate_shift_ann", "cpi_vol_ann")
                )
                self.assertIsNotNone(
                    res.cross_gamma("real_rate_shift_ann", "cpi_vol_ann")
                )

        # Cross-gamma & volga FD verification on OTM Black CPI Call
        opt_c = CPIOptionTrade("cpi-c", 1_000_000.0, 0.04, 3.0, OptionType.CALL)
        res_c = compute_greeks(opt_c, black)
        hr, hv = 1e-4, 1e-4

        def cpi_px(dr_n: float, dv: float) -> float:
            m = _black_inflation_model(r_nom=0.04 + dr_n, cpi_vol=0.025 + dv)
            return float(
                benchmark_price_consumer_price_index_option(
                    m, 0.04, 3.0, notional=1_000_000.0, option_type="call"
                ).price
            )

        cross_nv_fd = (
            cpi_px(hr, hv) - cpi_px(hr, -hv) - cpi_px(-hr, hv) + cpi_px(-hr, -hv)
        ) / (4 * hr * hv)
        volga_fd = (cpi_px(0.0, hv) - 2 * res_c.price + cpi_px(0.0, -hv)) / (hv * hv)
        self.assertTrue(
            math.isclose(
                float(res_c.cross_gamma("nominal_rate_shift_ann", "cpi_vol_ann") or 0.0),
                cross_nv_fd,
                rel_tol=1e-3,
                abs_tol=1e-1,
            )
        )
        self.assertTrue(
            math.isclose(float(res_c.volga or 0.0), volga_fd, rel_tol=1e-3, abs_tol=1e-1)
        )

        # Pathwise MC for ATM Black CPI option
        opt_atm = CPIOptionTrade("cpi-atm", 1_000_000.0, 0.025, 3.0, OptionType.CALL)
        res_atm = compute_greeks(opt_atm, black)
        mc_c = compute_greeks(
            opt_atm, black, method="monte_carlo", n_paths=16_384, seed=42
        )
        self.assertIsNone(mc_c.hessian)
        self.assertAlmostEqual(mc_c.price / res_atm.price, 1.0, delta=5e-3)
        self.assertAlmostEqual(
            float(mc_c.vega or 0.0) / float(res_atm.vega or 1.0), 1.0, delta=5e-3
        )

        # Zero-vol intrinsic fallback (ITM and OTM)
        zero_black = _black_inflation_model(cpi_vol=0.0)
        res_z_itm = compute_greeks(opt_atm, zero_black)
        self.assertAlmostEqual(
            res_z_itm.price,
            float(
                benchmark_price_consumer_price_index_option(
                    zero_black, 0.025, 3.0, notional=1_000_000.0, option_type="call"
                ).price
            ),
            places=6,
        )
        res_z_otm = compute_greeks(opt_c, zero_black)
        self.assertAlmostEqual(res_z_otm.price, 0.0, places=6)

        # JY with Hull-White drivers and zero-IR-vol JY on CPI option
        jy_hw = _jy_inflation_model(use_lgm=False)
        res_jy_hw = compute_greeks(opt_atm, jy_hw)
        self.assertAlmostEqual(
            res_jy_hw.price,
            float(
                benchmark_price_consumer_price_index_option(
                    jy_hw, 0.025, 3.0, notional=1_000_000.0, option_type="call"
                ).price
            ),
            places=6,
        )
        tenors = np.array([0.0, 1.0, 3.0])
        jy_zero_ir = JarrowYildirimModel(
            nominal_ir_model=HullWhite1FModel(
                a_ann=0.03,
                sigma_ann=0.0,
                discount_curve_yrs=tenors,
                discount_factors=np.exp(-0.04 * tenors),
            ),
            real_ir_model=HullWhite1FModel(
                a_ann=0.04,
                sigma_ann=0.0,
                discount_curve_yrs=tenors,
                discount_factors=np.exp(-0.015 * tenors),
            ),
            base_cpi=100.0,
            cpi_vol_ann=0.025,
        )
        res_jy_z = compute_greeks(opt_atm, jy_zero_ir)
        self.assertAlmostEqual(res_jy_z.price, res_atm.price, places=6)
        self.assertIsNotNone(res_jy_z.rho_nominal)
        self.assertIsNotNone(res_jy_z.rho_real)

        # Receiver swaption parity / sign sanity
        lgm = _lgm_model()
        sw_rec = SwaptionTrade("sw-rec", 1_000_000.0, 1.0, 2.0, 0.03, is_payer=False)
        res_rec = compute_greeks(sw_rec, lgm)
        bench_rec = float(
            benchmark_price_swaption(
                lgm, 1.0, 2.0, 0.03, notional=1_000_000.0, is_payer=False
            ).price
        )
        self.assertTrue(
            math.isclose(res_rec.price, bench_rec, rel_tol=1e-9, abs_tol=1e-6)
        )
        self.assertGreater(float(res_rec.vega or 0.0), 0.0)

    def test_dual_operators_and_error_guards(self) -> None:
        """Cover Dual/Dual2 edge operators, reductions, and model validation guards."""
        d1 = Dual(2.0, np.array([1.0]))
        self.assertAlmostEqual(float((3.0 + d1).v), 5.0)
        d1_mean = typing.cast(Dual, dual_mean(d1))
        self.assertAlmostEqual(float(d1_mean.v), 2.0)
        relu_arr = typing.cast(np.ndarray, dual_relu(np.array([-1.0, 2.0])))
        self.assertAlmostEqual(float(relu_arr[1]), 2.0)

        d2_diag = Dual2(2.0, np.array([1.0, 0.0]), np.array([0.0, 0.0]))
        d2_full = Dual2(3.0, np.array([0.0, 1.0]), np.zeros((2, 2)))
        comb = d2_diag + d2_full
        self.assertTrue(comb.is_full_hessian)
        self.assertAlmostEqual(float((6.0 / d2_full).v), 2.0)
        self.assertAlmostEqual(float((d2_full**2).v), 9.0)
        d2_mean = typing.cast(Dual2, dual_mean(d2_full))
        self.assertAlmostEqual(float(d2_mean.v), 3.0)

        with self.assertRaises(TypeError):
            _ = d1**d1
        with self.assertRaises(TypeError):
            dual_relu(d2_full)
        with self.assertRaises(TypeError):
            _run_forward_ad(lambda p: typing.cast(typing.Any, 1.0), {"x": 1.0}, ("x",), 1)

        # _dual_slice and _dual_cumsum_exclusive across Dual2, Dual, ndarray
        vec_d2 = Dual2(np.array([1.0, 2.0]), np.ones((2, 1)), np.zeros((2, 1, 1)))
        vec_d1 = Dual(np.array([1.0, 2.0]), np.ones((2, 1)))
        vec_np = np.array([1.0, 2.0])
        self.assertAlmostEqual(float(_dual_slice(vec_d2, 1).v), 2.0)
        self.assertAlmostEqual(float(_dual_slice(vec_d1, 0).v), 1.0)
        self.assertAlmostEqual(float(_dual_slice(vec_np, 1)), 2.0)
        np.testing.assert_allclose(_dual_cumsum_exclusive(vec_d1).v, [0.0, 1.0])
        np.testing.assert_allclose(_dual_cumsum_exclusive(vec_np), [0.0, 1.0])

        # Unsupported InflationModel / FXModel without spot_fx guards
        class DummyInf(InflationModel):
            @property
            def model_name(self) -> str:
                return "dummy_inf"

            @property
            def base_cpi(self) -> float:
                return 100.0

            def forward_cpi(self, maturity_yrs: float) -> float:
                return 100.0

            def zero_coupon_inflation_swap_rate(self, maturity_yrs: float) -> float:
                return 0.0

            def simulate_paths(
                self, maturity_yrs: float, n_paths: int, n_steps: int, *args: typing.Any, **kwargs: typing.Any
            ) -> typing.Any:
                raise NotImplementedError

        self.assertEqual(
            float(_inflation_nominal_df({"nominal_rate_shift_ann": 0.0}, DummyInf(), 0.0)),
            1.0,
        )
        self.assertEqual(
            float(_inflation_real_df({"real_rate_shift_ann": 0.0}, DummyInf(), 0.0)),
            1.0,
        )
        with self.assertRaises(TypeError):
            _inflation_nominal_df({"nominal_rate_shift_ann": 0.0}, DummyInf(), 1.0)
        with self.assertRaises(TypeError):
            _inflation_real_df({"real_rate_shift_ann": 0.0}, DummyInf(), 1.0)

        class NoSpotFX(FXModel):
            @property
            def model_name(self) -> str:
                return "no_spot"

            @property
            def spot_fx(self) -> float:
                return float("nan")

            def domestic_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
                return np.ones_like(t, dtype=np.float64)

            def foreign_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
                return np.ones_like(t, dtype=np.float64)

            def simulate_paths(
                self, maturity_yrs: float, n_paths: int, n_steps: int, *args: typing.Any, **kwargs: typing.Any
            ) -> typing.Any:
                raise NotImplementedError

        from xvasim import FXForwardTrade

        with self.assertRaises(TypeError):
            compute_greeks(FXForwardTrade("f", 10.0, 1.0, 1.0), "not_a_model")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_greeks(FXForwardTrade("f", 10.0, 1.0, 1.0), NoSpotFX())
