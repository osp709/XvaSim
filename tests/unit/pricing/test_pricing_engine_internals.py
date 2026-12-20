"""Tests for internal pricing engine helper routines, validation, and error branches."""

import importlib
import typing
import unittest

import numpy as np

import xvasim
import xvasim.pricing as xvasim_pricing
from xvasim.models.base import FXModel, InflationModel, InterestRateModel
from xvasim.models.fx.garman_kohlhagen import (
    GarmanKohlhagenFXModel,
    GarmanKohlhagenFXParams,
)
from xvasim.models.fx.heston import HestonFXParams
from xvasim.models.fx.two_currency import TwoCurrencyFXModel
from xvasim.models.inflation.black_inflation import BlackInflationModel
from xvasim.models.inflation.jarrow_yildirim import JarrowYildirimModel
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMParams
from xvasim.pricing import (
    OptionType,
    SwapLegType,
    benchmark_price_consumer_price_index_option,
    benchmark_price_foreign_exchange_forward,
    benchmark_price_foreign_exchange_option,
    benchmark_price_interest_rate_swap,
    benchmark_price_year_on_year_inflation_swap,
    benchmark_price_zero_coupon_inflation_swap,
    price_consumer_price_index_option,
    price_cross_currency_swap,
    price_digital_option,
    price_foreign_exchange_forward,
    price_foreign_exchange_option,
    price_interest_rate_swap,
    price_year_on_year_inflation_swap,
    price_zero_coupon_inflation_swap,
)
from xvasim.pricing.common import (
    _compute_h_function,
    _compute_zeta,
    _discount_path,
    _instantaneous_forward,
    _resolve_fx_model,
    _resolve_option_type,
    _resolve_payoff_type,
)


class TestPricingEngineInternals(unittest.TestCase):
    """Unit tests for pricing engine edge cases, type checks, and internal calculations."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 1.0, 5.0])
        self.dfs_dom = np.exp(-0.03 * self.tenors)
        self.dfs_for = np.exp(-0.015 * self.tenors)

        self.gk_model = GarmanKohlhagenFXModel(
            spot_fx=1.15,
            fx_vol_ann=0.12,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.015,
        )

        dom_hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        for_hw = HullWhite1FModel(
            a_ann=0.04,
            sigma_ann=0.012,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        self.corr = np.array(
            [
                [1.0, 0.3, 0.2],
                [0.3, 1.0, -0.1],
                [0.2, -0.1, 1.0],
            ]
        )
        self.two_curr_model = TwoCurrencyFXModel(
            domestic_ir_model=dom_hw,
            foreign_ir_model=for_hw,
            spot_fx=1.15,
            fx_vol_ann=0.12,
            correlation_matrix=self.corr,
        )

        self.dom_lgm_params = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.01]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        self.for_lgm_params = LGMParams(
            kappa_ann=0.04,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.012]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )

    def test_h_and_zeta_helpers(self) -> None:
        """Verify _compute_h_function, _compute_zeta, _instantaneous_forward, and _discount_path."""
        h_0 = _compute_h_function(0.0, 0.03)
        self.assertEqual(float(h_0), 0.0)

        h_zero_k = _compute_h_function(np.array([1.0, 2.0]), 0.0)
        np.testing.assert_allclose(h_zero_k, [1.0, 2.0])

        grid = np.array([1.0, 5.0])
        vals = np.array([0.01, 0.012])
        self.assertEqual(_compute_zeta(0.0, grid, vals, 0.03), 0.0)
        self.assertEqual(_compute_zeta(-1.0, grid, vals, 0.03), 0.0)

        # Instantaneous forward helper
        fwd = _instantaneous_forward(1.0, self.tenors, self.dfs_dom)
        self.assertAlmostEqual(fwd, 0.03, places=3)

        # Discount path helper
        times = np.array([0.0, 0.5, 1.0])
        x_state = np.zeros((10, 3))
        df_paths = _discount_path(self.dom_lgm_params, x_state, times)
        self.assertEqual(df_paths.shape, (10, 3))
        np.testing.assert_allclose(df_paths[:, 0], 1.0)

    def test_fx_lgm_forward_and_option_pricing(self) -> None:
        """Verify pricing with TwoCurrencyFXModel for forwards and options."""
        fx_model = TwoCurrencyFXModel.from_ir_models(
            domestic=self.dom_lgm_params,
            foreign=self.for_lgm_params,
            spot_fx=1.15,
            fx_vol_ann=0.12,
            correlation_matrix=self.corr,
        )
        # Forward benchmark and MC
        bm_fwd = benchmark_price_foreign_exchange_forward(
            fx_model, strike=1.15, maturity_yrs=1.0, notional=1000.0
        )
        self.assertIn("price", bm_fwd)

        mc_fwd = price_foreign_exchange_forward(
            fx_model,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1000.0,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", mc_fwd)

        # Option benchmark and MC Call
        bm_opt_call = benchmark_price_foreign_exchange_option(
            fx_model,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.CALL,
        )
        self.assertGreater(bm_opt_call["price"], 0.0)

        mc_opt_call = price_foreign_exchange_option(
            fx_model,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.CALL,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", mc_opt_call)

        # Option benchmark and MC Put
        bm_opt_put = benchmark_price_foreign_exchange_option(
            fx_model,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.PUT,
        )
        self.assertGreater(bm_opt_put["price"], 0.0)

        mc_opt_put = price_foreign_exchange_option(
            fx_model,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.PUT,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", mc_opt_put)

    def test_zero_vol_intrinsic_benchmark_options(self) -> None:
        """Verify small vol intrinsic option pricing branches."""
        zero_vol_params = TwoCurrencyFXModel.from_ir_models(
            domestic=self.dom_lgm_params,
            foreign=self.for_lgm_params,
            spot_fx=1.15,
            fx_vol_ann=0.0,
            correlation_matrix=self.corr,
        )
        res_call = benchmark_price_foreign_exchange_option(
            zero_vol_params,
            strike=1.10,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.CALL,
        )
        self.assertGreater(res_call["price"], 0.0)

        res_put = benchmark_price_foreign_exchange_option(
            zero_vol_params,
            strike=1.20,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.PUT,
        )
        self.assertGreater(res_put["price"], 0.0)

        # TwoCurrencyFXModel with zero vol
        zero_vol_model = TwoCurrencyFXModel(
            domestic_ir_model=self.two_curr_model.domestic_ir_model,
            foreign_ir_model=self.two_curr_model.foreign_ir_model,
            spot_fx=1.15,
            fx_vol_ann=0.0,
            correlation_matrix=self.corr,
        )
        res_call_2 = benchmark_price_foreign_exchange_option(
            zero_vol_model,
            strike=1.10,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type="call",
        )
        self.assertGreater(res_call_2["price"], 0.0)

        res_put_2 = benchmark_price_foreign_exchange_option(
            zero_vol_model,
            strike=1.20,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type="put",
        )
        self.assertGreater(res_put_2["price"], 0.0)

    def test_fx_forward_type_errors(self) -> None:
        """Invalid model type passed to FX forward pricer raises TypeError."""
        with self.assertRaises(TypeError):
            price_foreign_exchange_forward("invalid_model", 1.15, 1.0, notional=1000.0)  # type: ignore
        with self.assertRaises(TypeError):
            benchmark_price_foreign_exchange_forward("invalid_model", 1.15, 1.0, notional=1000.0)  # type: ignore

    def test_fx_option_option_type_validation(self) -> None:
        """Invalid option_type raises ValueError or TypeError."""
        with self.assertRaises(ValueError):
            benchmark_price_foreign_exchange_option(
                self.gk_model, 1.15, 1.0, notional=1.0, option_type="invalid"
            )
        with self.assertRaises(TypeError):
            benchmark_price_foreign_exchange_option(
                self.gk_model, 1.15, 1.0, notional=1.0, option_type=12345  # type: ignore
            )
        with self.assertRaises(TypeError):
            price_foreign_exchange_option("invalid_model", 1.15, 1.0, notional=1.0)  # type: ignore
        with self.assertRaises(ValueError):
            price_foreign_exchange_option(
                self.gk_model, 1.15, 1.0, notional=1.0, option_type="invalid"
            )
        with self.assertRaises(TypeError):
            price_foreign_exchange_option(
                self.gk_model, 1.15, 1.0, notional=1.0, option_type=12345  # type: ignore
            )

    def test_inflation_pricer_type_validation(self) -> None:
        """Invalid model type passed to inflation pricers raises TypeError."""
        with self.assertRaises(TypeError):
            benchmark_price_zero_coupon_inflation_swap("invalid_model", 0.02, 5.0)  # type: ignore
        with self.assertRaises(TypeError):
            benchmark_price_consumer_price_index_option("invalid_model", 0.02, 5.0)  # type: ignore
        with self.assertRaises(TypeError):
            price_zero_coupon_inflation_swap("invalid_model", 0.02, 5.0)  # type: ignore
        with self.assertRaises(TypeError):
            price_consumer_price_index_option("invalid_model", 0.02, 5.0)  # type: ignore
        with self.assertRaises(TypeError):
            price_year_on_year_inflation_swap(
                "invalid_model", 0.02, payment_times_yrs=[1.0, 2.0]  # type: ignore
            )

    def test_inflation_pricer_n_paths_none_and_empty_schedules(self) -> None:
        """Verify n_paths=None returns analytical benchmark and empty payment schedules."""
        black = BlackInflationModel(
            nominal_discount_curve_yrs=self.tenors,
            nominal_discount_factors=self.dfs_dom,
            real_discount_curve_yrs=self.tenors,
            real_discount_factors=self.dfs_for,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
        )
        res_zcis = price_zero_coupon_inflation_swap(
            black, strike_rate_ann=0.02, maturity_yrs=5.0, n_paths=None
        )
        self.assertIn("price", res_zcis)

        res_cpi = price_consumer_price_index_option(
            black, strike_rate_ann=0.02, maturity_yrs=5.0, n_paths=None
        )
        self.assertIn("price", res_cpi)

        res_yoy_empty = price_year_on_year_inflation_swap(
            black, fixed_rate_ann=0.02, payment_times_yrs=[]
        )
        self.assertEqual(res_yoy_empty["price"], 0.0)

    def test_jarrow_yildirim_cpi_option_benchmark(self) -> None:
        """Verify analytical CPI option benchmark for JarrowYildirimModel."""
        nom_hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        real_hw = HullWhite1FModel(
            a_ann=0.02,
            sigma_ann=0.008,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        corr = np.array(
            [
                [1.0, 0.4, 0.2],
                [0.4, 1.0, -0.1],
                [0.2, -0.1, 1.0],
            ]
        )
        jy_model = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_hw,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
            correlation_matrix=corr,
        )

        res_call = benchmark_price_consumer_price_index_option(
            model=jy_model,
            strike_rate_ann=0.02,
            maturity_yrs=5.0,
            option_type=OptionType.CALL,
            notional=1000.0,
        )
        self.assertIn("price", res_call)
        self.assertGreater(res_call["price"], 0.0)

        res_put = benchmark_price_consumer_price_index_option(
            model=jy_model,
            strike_rate_ann=0.02,
            maturity_yrs=5.0,
            option_type="put",
            notional=1000.0,
        )
        self.assertIn("price", res_put)
        self.assertGreater(res_put["price"], 0.0)

    def test_irs_with_lgm_params(self) -> None:
        """Verify IRS pricing with LGMParams dataclass directly."""
        bm = benchmark_price_interest_rate_swap(
            self.dom_lgm_params, fixed_rate_ann=0.03, tenor_yrs=3.0
        )
        self.assertIn("price", bm)

        mc = price_interest_rate_swap(
            self.dom_lgm_params, fixed_rate_ann=0.03, tenor_yrs=3.0, n_paths=50, seed=42
        )
        self.assertIn("price", mc)

    def test_xccy_fixed_fixed_branches(self) -> None:
        """Verify Fixed-Fixed XCCY and fair rate solver."""
        res_payer = price_cross_currency_swap(
            model=self.two_curr_model,
            tenor_yrs=3.0,
            domestic_leg_type=SwapLegType.FIXED,
            foreign_leg_type=SwapLegType.FIXED,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.02,
            is_domestic_payer=True,
            exchange_notionals=True,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", res_payer)
        self.assertGreater(res_payer["fair_foreign_rate"], 0.0)
        self.assertGreater(res_payer["fair_domestic_rate"], 0.0)

        res_receiver = price_cross_currency_swap(
            model=self.two_curr_model,
            tenor_yrs=3.0,
            domestic_leg_type=SwapLegType.FIXED,
            foreign_leg_type=SwapLegType.FIXED,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.02,
            is_domestic_payer=False,
            exchange_notionals=True,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", res_receiver)

    def test_xccy_floating_floating_receiver(self) -> None:
        """Verify Float-Float XCCY with is_domestic_payer=False and exchange_notionals=False."""
        res = price_cross_currency_swap(
            model=self.two_curr_model,
            tenor_yrs=2.0,
            domestic_leg_type=SwapLegType.FLOATING,
            foreign_leg_type=SwapLegType.FLOATING,
            is_domestic_payer=False,
            exchange_notionals=False,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", res)
        self.assertEqual(res["notional_exchange_pv"], 0.0)

    def test_ir_model_validation_and_receiver_irs(self) -> None:
        """Verify IRS receiver swap simulation and invalid model type handling."""
        res_receiver = price_interest_rate_swap(
            model=self.two_curr_model.domestic_ir_model,
            fixed_rate_ann=0.03,
            tenor_yrs=2.0,
            is_payer=False,
            n_paths=50,
            seed=42,
        )
        self.assertIn("price", res_receiver)

        with self.assertRaises(TypeError):
            benchmark_price_interest_rate_swap(
                "invalid_model", fixed_rate_ann=0.03, tenor_yrs=2.0  # type: ignore
            )

    def test_cpi_option_validation_and_generic_inflation_model(self) -> None:
        """Verify CPI option error handling and generic InflationModel fallback."""
        nom_hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        real_hw = HullWhite1FModel(
            a_ann=0.02,
            sigma_ann=0.008,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        jy_zero_vol = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_hw,
            base_cpi=100.0,
            cpi_vol_ann=0.0,
            correlation_matrix=np.eye(3),
        )

        with self.assertRaises(ValueError):
            benchmark_price_consumer_price_index_option(
                jy_zero_vol, 0.02, 1.0, option_type="invalid"
            )
        with self.assertRaises(TypeError):
            benchmark_price_consumer_price_index_option(
                jy_zero_vol, 0.02, 1.0, option_type=12345  # type: ignore
            )

        # Jarrow-Yildirim with zero volatility intrinsic branch
        res_jy_call = benchmark_price_consumer_price_index_option(
            jy_zero_vol, strike_rate_ann=0.01, maturity_yrs=1.0, option_type="call"
        )
        self.assertGreater(res_jy_call["price"], 0.0)

        res_jy_put = benchmark_price_consumer_price_index_option(
            jy_zero_vol, strike_rate_ann=0.05, maturity_yrs=1.0, option_type="put"
        )
        self.assertGreater(res_jy_put["price"], 0.0)

    def test_custom_fx_model_discount_factor_interface(self) -> None:
        """Verify a custom FXModel implementing the discount-factor interface."""

        class DummyFXModel(FXModel):
            @property
            def model_name(self) -> str:
                return "dummy_fx"

            @property
            def num_factors(self) -> int:
                return 1

            @property
            def spot_fx(self) -> float:
                return 1.15

            def domestic_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
                t_arr = np.asarray(t, dtype=np.float64)
                return np.exp(-0.03 * t_arr)

            def foreign_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
                t_arr = np.asarray(t, dtype=np.float64)
                return np.exp(-0.01 * t_arr)

            def simulate_paths(
                self, maturity_yrs: float, n_paths: int, n_steps: int, *args: typing.Any, **kwargs: typing.Any
            ) -> tuple[np.ndarray, np.ndarray]:
                times = np.linspace(0.0, maturity_yrs, n_steps + 1)
                paths = np.full((n_paths, n_steps + 1), 1.15)
                return times, paths

        dummy = DummyFXModel()
        bm = benchmark_price_foreign_exchange_forward(
            dummy, strike=1.15, maturity_yrs=1.0, notional=1000.0
        )
        self.assertIn("price", bm)

        res = price_foreign_exchange_forward(
            dummy, strike=1.15, maturity_yrs=1.0, notional=1000.0, n_paths=20
        )
        self.assertIn("price", res)

        opt = price_foreign_exchange_option(
            dummy, strike=1.15, maturity_yrs=1.0, notional=1.0, n_paths=20
        )
        self.assertIn("price", opt)

    def test_modularization_boundary_and_exports(self) -> None:
        """Verify xvasim.pricing modularization exports and absence of legacy module."""
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("xvasim.pricing_engine")

        self.assertEqual(xvasim_pricing.__all__, sorted(xvasim_pricing.__all__))
        self.assertEqual(len(xvasim.__all__), len(set(xvasim.__all__)))
        for sym in xvasim_pricing.__all__:
            self.assertTrue(
                hasattr(xvasim, sym),
                f"xvasim missing re-exported pricing symbol {sym!r}",
            )
            self.assertIn(sym, xvasim.__all__)

    def test_common_resolution_and_zeta_edge_cases(self) -> None:
        """Cover _resolve_fx_model, _resolve_payoff_type, _resolve_option_type, _compute_zeta."""
        gk_params = GarmanKohlhagenFXParams(
            spot_fx=1.15,
            fx_vol_ann=0.12,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.015,
        )
        heston_params = HestonFXParams(
            spot_fx=1.15,
            v_0=0.04,
            kappa_ann=1.5,
            theta_ann=0.04,
            sigma_v_ann=0.2,
            rho=-0.4,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.015,
        )
        self.assertIsInstance(
            _resolve_fx_model(params=gk_params), GarmanKohlhagenFXModel
        )
        self.assertEqual(_resolve_fx_model(params=heston_params).spot_fx, 1.15)
        with self.assertRaises(ValueError):
            _resolve_fx_model()
        with self.assertRaises(TypeError):
            _resolve_fx_model(model="invalid")  # type: ignore[arg-type]

        self.assertTrue(_resolve_payoff_type("cash"))
        self.assertFalse(_resolve_payoff_type("asset"))
        with self.assertRaises(TypeError):
            _resolve_payoff_type(123)  # type: ignore[arg-type]

        self.assertTrue(_resolve_option_type(OptionType.CALL))
        self.assertFalse(_resolve_option_type("put"))
        with self.assertRaises(ValueError):
            _resolve_option_type("invalid")
        with self.assertRaises(TypeError):
            _resolve_option_type(123)  # type: ignore[arg-type]

        # Duplicate grid breakpoint (ds <= 0), t beyond grid, and kappa == 0
        grid = np.array([1.0, 1.0, 3.0], dtype=np.float64)
        vals = np.array([0.01, 0.01, 0.02], dtype=np.float64)
        zeta_zero_k = _compute_zeta(5.0, grid, vals, 0.0)
        self.assertAlmostEqual(zeta_zero_k, 0.01**2 * 1.0 + 0.02**2 * 2.0, places=12)

    def test_digital_option_two_currency_mc(self) -> None:
        """Cover price_digital_option TwoCurrencyFXModel Monte Carlo branch."""
        res = price_digital_option(
            model=self.two_curr_model,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type="call",
            payoff_type="cash",
            cash_amount=1.0,
            n_paths=64,
            n_steps=20,
            seed=42,
        )
        self.assertIn("price", res)
        self.assertIn("analytical_benchmark_price", res)
        self.assertGreater(float(res["price"]), 0.0)

    def test_xccy_generic_fx_model_duck_typing_and_type_error(self) -> None:
        """Cover generic FXModel with domestic/foreign IR models and invalid model error."""

        class GenericTwoCurrencyFX(FXModel):
            def __init__(
                self, dom_ir: InterestRateModel, for_ir: InterestRateModel
            ) -> None:
                self.domestic_ir_model = dom_ir
                self.foreign_ir_model = for_ir

            @property
            def model_name(self) -> str:
                return "generic_two_ccy"

            @property
            def spot_fx(self) -> float:
                return 1.15

            def domestic_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
                return self.domestic_ir_model.interpolate_discount_factor(t)

            def foreign_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
                return self.foreign_ir_model.interpolate_discount_factor(t)

            def simulate_paths(
                self, maturity_yrs: float, n_paths: int, n_steps: int, *args: typing.Any, **kwargs: typing.Any
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                times = np.linspace(0.0, maturity_yrs, n_steps + 1)
                x_d = self.domestic_ir_model.simulate_paths(times, n_paths, seed=1)
                x_f = self.foreign_ir_model.simulate_paths(times, n_paths, seed=2)
                fx = np.full((n_paths, n_steps + 1), 1.15, dtype=np.float64)
                return times, x_d, x_f, fx

        generic_fx = GenericTwoCurrencyFX(
            self.two_curr_model.domestic_ir_model,
            self.two_curr_model.foreign_ir_model,
        )
        bm = price_cross_currency_swap(
            model=generic_fx,
            tenor_yrs=2.0,
            domestic_rate_ann=0.03,
            n_paths=None,
        )
        self.assertIn("price", bm)

        with self.assertRaises(TypeError):
            price_cross_currency_swap(
                model=self.gk_model,
                tenor_yrs=2.0,
                domestic_rate_ann=0.03,
                n_paths=None,
            )

    def test_custom_inflation_model_and_zero_variance_jy_cpi(self) -> None:
        """Cover generic InflationModel fallbacks and zero-variance JY CPI option."""

        class CustomInflationModel(InflationModel):
            @property
            def model_name(self) -> str:
                return "custom_inflation"

            @property
            def base_cpi(self) -> float:
                return 100.0

            def forward_cpi(self, maturity_yrs: float) -> float:
                return 100.0 * float(np.exp(0.025 * maturity_yrs))

            def zero_coupon_inflation_swap_rate(self, maturity_yrs: float) -> float:
                return float(np.exp(0.025) - 1.0)

            def simulate_paths(
                self, maturity_yrs: float, n_paths: int, n_steps: int, *args: typing.Any, **kwargs: typing.Any
            ) -> typing.Any:
                raise NotImplementedError

        custom_inf = CustomInflationModel()
        res_zcis = benchmark_price_zero_coupon_inflation_swap(
            custom_inf, strike_rate_ann=0.02, maturity_yrs=2.0
        )
        self.assertGreater(res_zcis["price"], 0.0)

        res_yoy = benchmark_price_year_on_year_inflation_swap(
            custom_inf, fixed_rate_ann=0.02, payment_times_yrs=[1.0, 2.0]
        )
        self.assertGreater(res_yoy["price"], 0.0)

        res_cpi_call = benchmark_price_consumer_price_index_option(
            custom_inf, strike_rate_ann=0.01, maturity_yrs=2.0, option_type="call"
        )
        self.assertGreater(res_cpi_call["price"], 0.0)
        res_cpi_put = benchmark_price_consumer_price_index_option(
            custom_inf, strike_rate_ann=0.04, maturity_yrs=2.0, option_type="put"
        )
        self.assertGreater(res_cpi_put["price"], 0.0)

        # Strictly zero-variance JY model (zero IR vols + zero CPI vol)
        nom_hw_0 = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.0,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        real_hw_0 = HullWhite1FModel(
            a_ann=0.02,
            sigma_ann=0.0,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        jy_det = JarrowYildirimModel(
            nominal_ir_model=nom_hw_0,
            real_ir_model=real_hw_0,
            base_cpi=100.0,
            cpi_vol_ann=0.0,
            correlation_matrix=np.eye(3),
        )
        det_call = benchmark_price_consumer_price_index_option(
            jy_det, strike_rate_ann=0.005, maturity_yrs=1.0, option_type="call"
        )
        self.assertGreater(det_call["price"], 0.0)
        det_put = benchmark_price_consumer_price_index_option(
            jy_det, strike_rate_ann=0.05, maturity_yrs=1.0, option_type="put"
        )
        self.assertGreater(det_put["price"], 0.0)


if __name__ == "__main__":
    unittest.main()
