"""Unit tests for IR, Inflation, and multi-asset portfolio exposure & XVA."""

import dataclasses
import typing
import unittest

import numpy as np
import pytest

from tests.helpers.test_curves import (
    get_standard_credit_curve,
    get_standard_discount_curve,
)
from xvasim import (
    CSA,
    BlackInflationModel,
    CIRInterestRateModel,
    CPIOptionTrade,
    ForwardRateAgreementTrade,
    FXForwardTrade,
    GarmanKohlhagenFXModel,
    HullWhite1FModel,
    InterestRateSwapTrade,
    JarrowYildirimModel,
    LGMModel,
    LGMParams,
    MarketSimulation,
    OptionType,
    Portfolio,
    RandomSequenceType,
    SwaptionTrade,
    TwoCurrencyFXModel,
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
    compute_portfolio_exposure,
    compute_portfolio_xva,
    simulate_market,
)
from xvasim.models.base import InflationModel


def _lgm_model() -> LGMModel:
    tenors, dfs = get_standard_discount_curve()
    return LGMModel(
        kappa_ann=0.03,
        sigma_grid_yrs=np.array([1.0, 3.0, 5.0, 10.0, 30.0]),
        sigma_values_ann=np.array([0.010, 0.011, 0.012, 0.013, 0.012]),
        discount_curve_yrs=tenors,
        discount_factors=dfs,
    )


def _hw_model() -> HullWhite1FModel:
    tenors, dfs = get_standard_discount_curve()
    return HullWhite1FModel(
        a_ann=0.04,
        sigma_ann=0.012,
        discount_curve_yrs=tenors,
        discount_factors=dfs,
    )


def _vasicek_model() -> VasicekModel:
    return VasicekModel(
        kappa_ann=0.10,
        theta_ann=0.03,
        sigma_ann=0.01,
        r0_ann=0.025,
    )


def _cir_ir_model() -> CIRInterestRateModel:
    return CIRInterestRateModel(
        kappa_ann=0.20,
        theta_ann=0.035,
        sigma_ann=0.04,
        r0_ann=0.025,
    )


def _black_inflation_model(cpi_vol_ann: float = 0.02) -> BlackInflationModel:
    tenors, nom_dfs = get_standard_discount_curve()
    real_dfs = np.exp(-0.01 * tenors)
    return BlackInflationModel(
        nominal_discount_curve_yrs=tenors,
        nominal_discount_factors=nom_dfs,
        real_discount_curve_yrs=tenors,
        real_discount_factors=real_dfs,
        base_cpi=100.0,
        cpi_vol_ann=cpi_vol_ann,
    )


def _jy_model() -> JarrowYildirimModel:
    tenors, nom_dfs = get_standard_discount_curve()
    real_dfs = np.exp(-0.01 * tenors)
    nom_ir = LGMModel(
        kappa_ann=0.03,
        sigma_grid_yrs=np.array([1.0, 3.0, 5.0, 10.0, 30.0]),
        sigma_values_ann=np.array([0.009, 0.010, 0.010, 0.011, 0.010]),
        discount_curve_yrs=tenors,
        discount_factors=nom_dfs,
    )
    real_ir = HullWhite1FModel(
        a_ann=0.04,
        sigma_ann=0.008,
        discount_curve_yrs=tenors,
        discount_factors=real_dfs,
    )
    corr = np.array(
        [
            [1.0, 0.2, 0.1],
            [0.2, 1.0, -0.15],
            [0.1, -0.15, 1.0],
        ]
    )
    return JarrowYildirimModel(
        nominal_ir_model=nom_ir,
        real_ir_model=real_ir,
        base_cpi=100.0,
        cpi_vol_ann=0.018,
        correlation_matrix=corr,
    )


@pytest.mark.unit
class TestPortfolioIRTrades(unittest.TestCase):
    """Tests for FRA, IRS, and Swaption conditional valuation in Portfolio."""

    def test_fra_t0_and_lifecycle_values(self) -> None:
        model = _lgm_model()
        fra_pay = ForwardRateAgreementTrade(
            trade_id="fra_pay",
            notional=1_000_000.0,
            fixed_rate_ann=0.028,
            start_yrs=1.0,
            end_yrs=2.0,
            is_payer=True,
        )
        fra_rec = ForwardRateAgreementTrade(
            trade_id="fra_rec",
            notional=1_000_000.0,
            fixed_rate_ann=0.028,
            start_yrs=1.0,
            end_yrs=2.0,
            is_payer=False,
        )
        sim = simulate_market(
            ir_model=model, maturity_yrs=3.0, n_steps=6, n_paths=64, seed=7
        )
        mtm_pay = fra_pay.value_paths(sim)
        mtm_rec = fra_rec.value_paths(sim)

        bench = benchmark_price_forward_rate_agreement(
            model=model,
            fixed_rate_ann=0.028,
            start_yrs=1.0,
            end_yrs=2.0,
            notional=1_000_000.0,
            is_payer=True,
        )
        np.testing.assert_allclose(mtm_pay[:, 0], bench["price"], rtol=1e-10)
        np.testing.assert_allclose(mtm_pay, -mtm_rec, atol=1e-10)
        # Settlement date (t=2.0) is non-zero; post-maturity (t>2.0) is zero.
        idx_settle = int(np.where(sim.times_yrs == 2.0)[0][0])
        self.assertGreater(float(np.std(mtm_pay[:, idx_settle])), 0.0)
        self.assertTrue(np.all(mtm_pay[:, -1] == 0.0))

    def test_fra_off_grid_fixing_and_t0_start(self) -> None:
        model = _hw_model()
        fra_t0 = ForwardRateAgreementTrade("fra0", 100_000.0, 0.03, 0.0, 1.0)
        fra_off = ForwardRateAgreementTrade("fra1", 100_000.0, 0.03, 0.75, 1.75)
        sim = simulate_market(
            ir_model=model, maturity_yrs=2.0, n_steps=4, n_paths=32, seed=9
        )
        m0 = fra_t0.value_paths(sim)
        m1 = fra_off.value_paths(sim)
        self.assertEqual(m0.shape, (32, 5))
        self.assertEqual(m1.shape, (32, 5))
        self.assertTrue(np.all(m0[:, -1] == 0.0))

    def test_irs_matches_analytical_benchmark_and_nets(self) -> None:
        model = _lgm_model()
        irs_pay = InterestRateSwapTrade(
            trade_id="irs_p",
            notional=500_000.0,
            fixed_rate_ann=0.032,
            tenor_yrs=3.0,
            pay_freq_yrs=0.5,
            spread_ann=0.001,
            is_payer=True,
        )
        irs_rec = InterestRateSwapTrade(
            trade_id="irs_r",
            notional=500_000.0,
            fixed_rate_ann=0.032,
            payment_times_yrs=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
            spread_ann=0.001,
            is_payer=False,
        )
        sim = simulate_market(model, 4.0, 8, 64, seed=11)
        mtm_p = irs_pay.value_paths(sim)
        mtm_r = irs_rec.value_paths(sim)

        bench = benchmark_price_interest_rate_swap(
            model=model,
            fixed_rate_ann=0.032,
            tenor_yrs=3.0,
            pay_freq_yrs=0.5,
            notional=500_000.0,
            spread_ann=0.001,
            is_payer=True,
        )
        np.testing.assert_allclose(mtm_p[:, 0], bench["price"], rtol=1e-10)
        np.testing.assert_allclose(mtm_p, -mtm_r, atol=1e-8)
        self.assertTrue(np.all(mtm_p[:, -1] == 0.0))

    def test_swaption_lgm_hw_vasicek_and_parity(self) -> None:
        for mdl in (_lgm_model(), _hw_model(), _vasicek_model()):
            payer = SwaptionTrade("swp_p", 100_000.0, 1.0, 2.0, 0.03, 0.5, True)
            rec = SwaptionTrade("swp_r", 100_000.0, 1.0, 2.0, 0.03, 0.5, False)
            sim = simulate_market(mdl, 2.0, 4, 32, seed=13)
            p_mtm = payer.value_paths(sim)
            r_mtm = rec.value_paths(sim)
            self.assertTrue(np.all(p_mtm[:, :3] >= -1e-12))
            self.assertTrue(np.all(r_mtm[:, :3] >= -1e-12))
            self.assertTrue(np.all(p_mtm[:, 3:] == 0.0))
            self.assertTrue(np.all(r_mtm[:, 3:] == 0.0))
            # Payer - Receiver == forward-starting swap mark at t=0
            p_t0 = p_mtm[0, 0] - r_mtm[0, 0]
            x0 = np.array(
                [mdl.r0_ann if isinstance(mdl, VasicekModel) else 0.0],
                dtype=np.float64,
            )
            dfs = np.array(
                [
                    float(mdl.zero_coupon_bond(0.0, t, x0)[0])
                    for t in (1.5, 2.0, 2.5, 3.0)
                ]
            )
            p_exp = float(mdl.zero_coupon_bond(0.0, 1.0, x0)[0])
            fwd_swap_t0 = 100_000.0 * ((p_exp - dfs[-1]) - 0.03 * 0.5 * np.sum(dfs))
            self.assertAlmostEqual(float(p_t0), float(fwd_swap_t0), places=4)

    def test_swaption_two_factor_lgm_matches_benchmark_closely(self) -> None:
        tenors, dfs = get_standard_discount_curve()
        two_f = TwoFactorLGM(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([1.0, 3.0, 5.0]),
            sigma_values_ann=np.array(
                [[0.008, 0.009, 0.009], [0.005, 0.006, 0.006]]
            ),
            discount_curve_yrs=tenors,
            discount_factors=dfs,
        )
        swp = SwaptionTrade("swp_2f", 100_000.0, 1.0, 2.0, 0.03, 0.5, True)
        sim = simulate_market(two_f, 1.0, 2, 16, seed=5)
        mtm = swp.value_paths(sim)
        bench = benchmark_price_swaption(two_f, 1.0, 2.0, 0.03, 0.5, 100_000.0, True)
        np.testing.assert_allclose(mtm[:, 0], bench["price"], rtol=1e-2)

    def test_cir_swaption_raises_not_implemented(self) -> None:
        cir = _cir_ir_model()
        sim = simulate_market(cir, 2.0, 4, 16, seed=3)
        fra = ForwardRateAgreementTrade("fra", 1000.0, 0.03, 0.5, 1.5)
        self.assertEqual(fra.value_paths(sim).shape, (16, 5))
        swp = SwaptionTrade("swp", 1000.0, 1.0, 1.0, 0.03)
        with self.assertRaises(NotImplementedError):
            swp.value_paths(sim)


@pytest.mark.unit
class TestPortfolioInflationTrades(unittest.TestCase):
    """Tests for ZCIS, YoY, and CPIOption conditional valuation in Portfolio."""

    def test_zcis_black_and_jy_match_benchmark(self) -> None:
        for mdl in (_black_inflation_model(), _jy_model()):
            zcis = ZeroCouponInflationSwapTrade(
                "zcis1", 100_000.0, 0.018, 2.0, is_payer=True
            )
            sim = simulate_market(
                inflation_model=mdl, maturity_yrs=3.0, n_steps=6, n_paths=32, seed=17
            )
            mtm = zcis.value_paths(sim)
            bench = benchmark_price_zero_coupon_inflation_swap(
                mdl, 0.018, 2.0, 100_000.0, True
            )
            np.testing.assert_allclose(mtm[:, 0], bench["price"], rtol=1e-10)
            idx_mat = int(np.where(sim.times_yrs == 2.0)[0][0])
            assert sim.cpi_index_paths is not None
            expected_payoff = 100_000.0 * (
                sim.cpi_index_paths[:, idx_mat] / mdl.base_cpi - 1.018**2.0
            )
            np.testing.assert_allclose(mtm[:, idx_mat], expected_payoff, rtol=1e-10)
            self.assertTrue(np.all(mtm[:, -1] == 0.0))

    def test_yoy_black_and_jy_match_benchmark_and_offgrid(self) -> None:
        for mdl in (_black_inflation_model(), _jy_model()):
            yoy = YearOnYearInflationSwapTrade(
                "yoy1", 100_000.0, 0.02, (1.0, 2.0), is_payer=True
            )
            sim = simulate_market(
                inflation_model=mdl, maturity_yrs=3.0, n_steps=6, n_paths=32, seed=19
            )
            mtm = yoy.value_paths(sim)
            bench = benchmark_price_year_on_year_inflation_swap(
                mdl, 0.02, [1.0, 2.0], 100_000.0, True
            )
            np.testing.assert_allclose(mtm[:, 0], bench["price"], rtol=1e-10)
            self.assertTrue(np.all(mtm[:, -1] == 0.0))

        # Off-grid YoY coupon date exercises log-linear CPI interpolation
        yoy_off = YearOnYearInflationSwapTrade("yoy_off", 50_000.0, 0.02, (0.75, 1.5))
        sim_coarse = simulate_market(
            inflation_model=_black_inflation_model(),
            maturity_yrs=2.0,
            n_steps=4,
            n_paths=16,
            seed=23,
        )
        self.assertEqual(yoy_off.value_paths(sim_coarse).shape, (16, 5))

    def test_cpi_option_black_jy_and_zero_vol(self) -> None:
        for mdl in (_black_inflation_model(), _jy_model()):
            call = CPIOptionTrade("c", 100_000.0, 0.019, 2.0, OptionType.CALL)
            put = CPIOptionTrade("p", 100_000.0, 0.019, 2.0, OptionType.PUT)
            zcis = ZeroCouponInflationSwapTrade("z", 100_000.0, 0.019, 2.0, True)
            sim = simulate_market(mdl, 3.0, 6, 32, seed=29)
            c_mtm = call.value_paths(sim)
            p_mtm = put.value_paths(sim)
            z_mtm = zcis.value_paths(sim)
            bench_c = benchmark_price_consumer_price_index_option(
                mdl, 0.019, 2.0, 100_000.0, "call"
            )
            np.testing.assert_allclose(c_mtm[:, 0], bench_c["price"], rtol=1e-10)
            np.testing.assert_allclose(c_mtm - p_mtm, z_mtm, atol=1e-6)
            self.assertTrue(np.all(c_mtm[:, -1] == 0.0))

        # Zero-vol fallback
        zero_inf = _black_inflation_model(cpi_vol_ann=0.0)
        sim0 = simulate_market(zero_inf, 2.0, 4, 8, seed=31)
        c0 = CPIOptionTrade("c0", 1_000.0, 0.01, 2.0, "call").value_paths(sim0)
        bench0 = benchmark_price_consumer_price_index_option(
            zero_inf, 0.01, 2.0, 1_000.0, "call"
        )
        np.testing.assert_allclose(c0[:, 0], bench0["price"], rtol=1e-10)


@pytest.mark.unit
class TestMultiAssetPortfolioAndValidation(unittest.TestCase):
    """Tests for multi-asset netting sets, custom Trades, and error guards."""

    def test_two_currency_drives_both_fx_and_domestic_ir_trades(self) -> None:
        tenors, dom_dfs = get_standard_discount_curve()
        for_dfs = np.exp(-0.02 * tenors)
        dom_ir = LGMModel(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([1.0, 3.0, 5.0]),
            sigma_values_ann=np.array([0.01, 0.011, 0.012]),
            discount_curve_yrs=tenors,
            discount_factors=dom_dfs,
        )
        for_ir = HullWhite1FModel(
            a_ann=0.04,
            sigma_ann=0.012,
            discount_curve_yrs=tenors,
            discount_factors=for_dfs,
        )
        two_ccy = TwoCurrencyFXModel(
            domestic_ir_model=dom_ir,
            foreign_ir_model=for_ir,
            spot_fx=1.20,
            fx_vol_ann=0.15,
            correlation_matrix=np.eye(3),
        )
        portfolio = Portfolio(
            portfolio_id="fx_ir_book",
            trades=[
                FXForwardTrade("fx1", 100_000.0, 1.21, 2.0),
                InterestRateSwapTrade("irs1", 200_000.0, 0.03, tenor_yrs=2.0),
                SwaptionTrade("swp1", 150_000.0, 1.0, 1.0, 0.03),
            ],
            csa=CSA(threshold_recv=5_000.0, threshold_post=5_000.0),
        )
        ccy_tenors, ccy_spreads = get_standard_credit_curve()
        res = compute_portfolio_xva(
            portfolio=portfolio,
            fx_model=two_ccy,
            maturity_yrs=3.0,
            n_steps=6,
            counterparty_credit_spreads_ann=ccy_spreads,
            own_credit_spreads_ann=ccy_spreads * 0.6,
            credit_tenors_yrs=ccy_tenors,
            n_paths=128,
            random_type=RandomSequenceType.SOBOL,
            seed=41,
        )
        self.assertGreater(res["cva"], 0.0)
        self.assertEqual(set(res["trade_mtm"]), {"fx1", "irs1", "swp1"})

    def test_combined_fx_ir_inflation_portfolio_xva(self) -> None:
        gk = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            fx_vol_ann=0.14,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.02,
        )
        lgm = _lgm_model()
        jy = _jy_model()
        portfolio = Portfolio(
            portfolio_id="tri_asset",
            trades=[
                FXForwardTrade("fx", 50_000.0, 1.21, 2.0),
                ForwardRateAgreementTrade("fra", 100_000.0, 0.03, 1.0, 2.0),
                ZeroCouponInflationSwapTrade("zcis", 100_000.0, 0.018, 2.0),
            ],
        )
        ccy_tenors, ccy_spreads = get_standard_credit_curve()
        res = compute_portfolio_xva(
            portfolio=portfolio,
            fx_model=gk,
            ir_model=LGMParams(
                kappa_ann=lgm.kappa_ann,
                sigma_grid_yrs=lgm.params.sigma_grid_yrs,
                sigma_values_ann=lgm.params.sigma_values_ann,
                discount_curve_yrs=lgm.discount_curve_yrs,
                discount_factors=lgm.discount_factors,
            ),
            inflation_model=jy,
            maturity_yrs=2.0,
            n_steps=4,
            counterparty_credit_spreads_ann=ccy_spreads,
            own_credit_spreads_ann=ccy_spreads * 0.6,
            credit_tenors_yrs=ccy_tenors,
            n_paths=64,
            seed=42,
        )
        self.assertGreater(res["cva"], 0.0)
        self.assertIsNotNone(res["ir_df_paths"])
        self.assertIsNotNone(res["cpi_index_paths"])

    def test_custom_protocol_trade_accepted(self) -> None:
        @dataclasses.dataclass(frozen=True)
        class CustomFlatTrade:
            trade_id: str
            notional: float
            maturity_yrs: float

            def value_paths(self, sim: MarketSimulation) -> np.ndarray:
                return np.full(
                    (sim.n_paths, sim.times_yrs.shape[0]),
                    self.notional,
                    dtype=np.float64,
                )

        lgm = _lgm_model()
        sim = simulate_market(ir_model=lgm, maturity_yrs=1.0, n_steps=2, n_paths=8)
        portfolio = Portfolio(trades=[CustomFlatTrade("custom", 250.0, 1.0)])
        res = compute_portfolio_exposure(portfolio, sim)
        np.testing.assert_allclose(res.net_mtm, 250.0)

    def test_missing_context_and_model_resolution_errors(self) -> None:
        lgm = _lgm_model()
        jy = _jy_model()
        with self.assertRaises(ValueError):
            simulate_market()
        with self.assertRaises(ValueError):
            simulate_market(lgm, ir_model=lgm)
        with self.assertRaises(ValueError):
            simulate_market(jy, inflation_model=jy)

        sim_ir = simulate_market(ir_model=lgm, maturity_yrs=2.0, n_steps=4, n_paths=8)
        with self.assertRaises(ValueError):
            FXForwardTrade("fx", 10.0, 1.2, 1.0).value_paths(sim_ir)
        with self.assertRaises(ValueError):
            ZeroCouponInflationSwapTrade("z", 10.0, 0.02, 1.0).value_paths(sim_ir)

        gk = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            fx_vol_ann=0.15,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.02,
        )
        sim_gk = simulate_market(gk, 2.0, 4, 8)
        with self.assertRaises(ValueError):
            ForwardRateAgreementTrade("fra", 10.0, 0.03, 0.5, 1.5).value_paths(
                sim_gk
            )

        with self.assertRaises(ValueError):
            compute_portfolio_xva(
                portfolio=Portfolio(trades=[ForwardRateAgreementTrade("f", 10.0, 0.03, 0.5, 1.0)]),
                ir_model=lgm,
                maturity_yrs=1.0,
                n_steps=2,
            )

    def test_market_simulation_shape_guards_and_deterministic_df_2d(self) -> None:
        """MarketSimulation rejects 1D/mismatched arrays; deterministic FX yields 2D DFs."""
        gk = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            fx_vol_ann=0.15,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.02,
        )
        sim_gk = simulate_market(gk, maturity_yrs=1.0, n_steps=4, n_paths=16)
        self.assertEqual(sim_gk.domestic_df_paths.shape, (16, 5))
        self.assertEqual(sim_gk.foreign_df_paths.shape, (16, 5))

        with self.assertRaises(ValueError):
            MarketSimulation(
                times_yrs=np.array([0.0, 0.5, 1.0]),
                n_paths=4,
                domestic_df_paths=np.ones(3, dtype=np.float64),
            )

        with self.assertRaises(ValueError):
            simulate_market(gk, maturity_yrs=0.0, n_steps=4, n_paths=8)
        with self.assertRaises(ValueError):
            simulate_market(gk, maturity_yrs=1.0, n_steps=0, n_paths=8)
        with self.assertRaises(ValueError):
            simulate_market(gk, maturity_yrs=1.0, n_steps=4, n_paths=0)

    def test_portfolio_edge_validation_and_fallbacks(self) -> None:
        """Cover trade validation, swaption edge cases, and inflation fallback branches."""
        with self.assertRaises(ValueError):
            FXForwardTrade("", 10.0, 1.2, 1.0)
        with self.assertRaises(ValueError):
            FXForwardTrade("bad-not", float("nan"), 1.2, 1.0)
        with self.assertRaises(ValueError):
            YearOnYearInflationSwapTrade("yoy-nan", 10.0, float("inf"), [1.0])

        # Manual MarketSimulation with fx_variance_paths, TwoCurrency, and JY contexts
        times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        var_paths = np.full((4, 3), 0.04, dtype=np.float64)
        sim_var = MarketSimulation(times_yrs=times, n_paths=4, fx_variance_paths=var_paths)
        np.testing.assert_allclose(sim_var.domestic_state_paths, 0.04)

        lgm = _lgm_model()
        tenors, _dfs = get_standard_discount_curve()
        for_lgm = LGMModel(
            kappa_ann=0.04,
            sigma_grid_yrs=np.array([1.0, 5.0]),
            sigma_values_ann=np.array([0.01, 0.011]),
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-0.02 * tenors),
        )
        two_ccy = TwoCurrencyFXModel(
            domestic_ir_model=lgm,
            foreign_ir_model=for_lgm,
            spot_fx=1.15,
            fx_vol_ann=0.10,
            correlation_matrix=np.eye(3),
        )
        # Separate ir_model alongside TwoCurrencyFXModel hits standalone IR branch
        other_lgm = _lgm_model()
        sim_sep = simulate_market(
            fx_model=two_ccy, ir_model=other_lgm, maturity_yrs=1.0, n_steps=2, n_paths=4
        )
        self.assertIsNotNone(sim_sep.ir_df_paths)

        # Manual MarketSimulation with TwoCurrencyFXModel (ir_model=None) & JY (ir_model=None)
        sim_two_manual = MarketSimulation(
            times_yrs=times,
            n_paths=4,
            fx_model=two_ccy,
            fx_spot_paths=np.full((4, 3), 1.15),
            domestic_state_paths=np.zeros((4, 3)),
            foreign_state_paths=np.zeros((4, 3)),
            domestic_df_paths=np.ones((4, 3)),
            foreign_df_paths=np.ones((4, 3)),
        )
        fra = ForwardRateAgreementTrade("fra-m", 100.0, 0.03, 0.5, 1.0)
        self.assertEqual(fra.value_paths(sim_two_manual).shape, (4, 3))

        jy = _jy_model()
        sim_jy_manual = MarketSimulation(
            times_yrs=times,
            n_paths=4,
            inflation_model=jy,
            ir_state_paths=np.zeros((4, 3)),
            cpi_index_paths=np.full((4, 3), 100.0),
        )
        self.assertEqual(fra.value_paths(sim_jy_manual).shape, (4, 3))

        # SwaptionTrade on CIR raises NotImplementedError; deep ITM/OTM LGM hits no-sign-change
        cir = _cir_ir_model()
        sim_cir = simulate_market(ir_model=cir, maturity_yrs=2.0, n_steps=4, n_paths=4)
        with self.assertRaises(NotImplementedError):
            SwaptionTrade("sw-cir", 100.0, 0.5, 1.0, 0.03).value_paths(sim_cir)

        sim_lgm = simulate_market(ir_model=lgm, maturity_yrs=3.0, n_steps=6, n_paths=8)
        deep_itm = SwaptionTrade("sw-itm", 100.0, 1.0, 1.0, -0.50, is_payer=True)
        deep_otm = SwaptionTrade("sw-otm", 100.0, 1.0, 1.0, 0.90, is_payer=True)
        itm_vals = deep_itm.value_paths(sim_lgm)
        self.assertTrue(np.all(itm_vals[:, :3] > 0.0))
        np.testing.assert_allclose(itm_vals[:, 3:], 0.0)
        np.testing.assert_allclose(deep_otm.value_paths(sim_lgm), 0.0)

        # Inflation trades with off-grid observation interpolation and custom InflationModel
        sim_black = simulate_market(
            inflation_model=_black_inflation_model(),
            maturity_yrs=2.0,
            n_steps=4,
            n_paths=8,
        )
        yoy_offgrid = YearOnYearInflationSwapTrade(
            "yoy-off", 100.0, 0.02, [0.75, 1.75]
        )
        self.assertEqual(yoy_offgrid.value_paths(sim_black).shape, (8, 5))

        class MinimalInflation(InflationModel):
            @property
            def model_name(self) -> str:
                return "minimal_inf"

            @property
            def base_cpi(self) -> float:
                return 100.0

            def forward_cpi(self, maturity_yrs: float) -> float:
                return 100.0 * float(np.exp(0.02 * maturity_yrs))

            def zero_coupon_inflation_swap_rate(self, maturity_yrs: float) -> float:
                return float(np.exp(0.02) - 1.0)

            def simulate_paths(
                self, maturity_yrs: float, n_paths: int, n_steps: int, *args: typing.Any, **kwargs: typing.Any
            ) -> typing.Any:
                raise NotImplementedError

        sim_min = MarketSimulation(
            times_yrs=times,
            n_paths=4,
            inflation_model=MinimalInflation(),
            cpi_index_paths=np.full((4, 3), 102.0),
        )
        with self.assertRaises(TypeError):
            ZeroCouponInflationSwapTrade("z-err", 100.0, 0.02, 1.0).value_paths(sim_min)

        class NominalRealBlackLike(MinimalInflation):
            def interpolate_nominal_df(self, t: float) -> float:
                return float(np.exp(-0.03 * t))

        sim_min_2 = MarketSimulation(
            times_yrs=times,
            n_paths=4,
            inflation_model=NominalRealBlackLike(),
            cpi_index_paths=np.full((4, 3), 102.0),
        )
        with self.assertRaises(TypeError):
            ZeroCouponInflationSwapTrade("z-err2", 100.0, 0.02, 1.0).value_paths(
                sim_min_2
            )

        # CPIOptionTrade zero-variance path for custom InflationModel (Monkeypatched bonds)
        sim_jy_short = simulate_market(
            inflation_model=jy, maturity_yrs=1.0, n_steps=2, n_paths=4
        )
        sim_custom_cpi = MarketSimulation(
            times_yrs=sim_jy_short.times_yrs,
            n_paths=4,
            inflation_model=MinimalInflation(),
            cpi_index_paths=sim_jy_short.cpi_index_paths,
        )
        with self.assertRaises(TypeError):
            CPIOptionTrade("cpi-err", 100.0, 0.01, 1.0).value_paths(sim_custom_cpi)
