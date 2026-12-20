"""Tests for binary (digital) FX option pricing."""

import unittest
from unittest import mock

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.fx.garman_kohlhagen import (
    GarmanKohlhagenFXModel,
    GarmanKohlhagenFXParams,
)
from xvasim.models.fx.heston import HestonFXModel
from xvasim.models.fx.two_currency import TwoCurrencyFXModel
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.pricing_engine import (
    benchmark_price_digital_option,
    price_digital_option,
)
from xvasim.qmc import RandomSequenceType


class TestFXDigitalOptionPricing(unittest.TestCase):
    """Unit tests for binary (cash/asset-or-nothing) FX option pricing."""

    def setUp(self) -> None:
        self.spot_fx = 1.20
        self.rd = 0.03
        self.rf = 0.015
        self.vol = 0.15
        self.maturity = 1.0
        self.notional = 5000.0
        self.cash_amount = 2.0
        self.model = GarmanKohlhagenFXModel(
            spot_fx=self.spot_fx,
            domestic_rate_ann=self.rd,
            foreign_rate_ann=self.rf,
            fx_vol_ann=self.vol,
        )
        self.df_d = np.exp(-self.rd * self.maturity)
        self.df_f = np.exp(-self.rf * self.maturity)
        self.fwd = self.spot_fx * self.df_f / self.df_d

    def test_cash_call_matches_manual_black(self) -> None:
        strike = 1.20
        total_std = self.vol * np.sqrt(self.maturity)
        d2 = (np.log(self.fwd / strike) - 0.5 * self.vol**2 * self.maturity) / total_std
        manual = (
            self.notional * self.cash_amount * self.df_d * float(self._norm_cdf(d2))
        )
        res = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="cash",
            cash_amount=self.cash_amount,
        )
        self.assertAlmostEqual(res["price"], manual, places=8)
        self.assertAlmostEqual(res["forward_fx"], self.fwd, places=8)

    def test_cash_put_matches_manual_black(self) -> None:
        strike = 1.25
        total_std = self.vol * np.sqrt(self.maturity)
        d2 = (np.log(self.fwd / strike) - 0.5 * self.vol**2 * self.maturity) / total_std
        manual = (
            self.notional * self.cash_amount * self.df_d * float(self._norm_cdf(-d2))
        )
        res = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="put",
            payoff_type="cash",
            cash_amount=self.cash_amount,
        )
        self.assertAlmostEqual(res["price"], manual, places=8)

    def test_asset_call_matches_manual_black(self) -> None:
        strike = 1.20
        total_std = self.vol * np.sqrt(self.maturity)
        d1 = (np.log(self.fwd / strike) + 0.5 * self.vol**2 * self.maturity) / total_std
        manual = (
            self.notional * self.df_d * self.fwd * float(self._norm_cdf(d1))
        )
        res = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="asset",
        )
        self.assertAlmostEqual(res["price"], manual, places=8)

    def test_asset_put_matches_manual_black(self) -> None:
        strike = 1.25
        total_std = self.vol * np.sqrt(self.maturity)
        d1 = (np.log(self.fwd / strike) + 0.5 * self.vol**2 * self.maturity) / total_std
        manual = (
            self.notional * self.df_d * self.fwd * float(self._norm_cdf(-d1))
        )
        res = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="put",
            payoff_type="asset",
        )
        self.assertAlmostEqual(res["price"], manual, places=8)

    def test_cash_call_put_complement(self) -> None:
        strike = 1.20
        call = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="cash",
            cash_amount=self.cash_amount,
        )["price"]
        put = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="put",
            payoff_type="cash",
            cash_amount=self.cash_amount,
        )["price"]
        self.assertAlmostEqual(call + put, self.notional * self.cash_amount * self.df_d, places=6)

    def test_asset_call_put_complement(self) -> None:
        strike = 1.20
        call = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="asset",
        )["price"]
        put = benchmark_price_digital_option(
            model=self.model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="put",
            payoff_type="asset",
        )["price"]
        self.assertAlmostEqual(
            call + put,
            self.notional * self.df_d * self.fwd,
            places=6,
        )

    def test_mc_cash_matches_benchmark(self) -> None:
        res = price_digital_option(
            model=self.model,
            strike=1.20,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="cash",
            cash_amount=self.cash_amount,
            n_paths=20000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_mc_asset_put_matches_benchmark(self) -> None:
        res = price_digital_option(
            model=self.model,
            strike=1.25,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="put",
            payoff_type="asset",
            n_paths=20000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_two_currency_model_cash_call(self) -> None:
        tenors = np.array([0.0, 0.5, 1.0, 2.0])
        dom = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-self.rd * tenors),
        )
        foreign = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=tenors,
            discount_factors=np.exp(-self.rf * tenors),
        )
        model = TwoCurrencyFXModel(
            domestic_ir_model=dom,
            foreign_ir_model=foreign,
            spot_fx=self.spot_fx,
            fx_vol_ann=self.vol,
            correlation_matrix=np.eye(3),
        )
        strike = 1.20
        total_std = self.vol * np.sqrt(self.maturity)
        d2 = (np.log(self.fwd / strike) - 0.5 * self.vol**2 * self.maturity) / total_std
        manual = (
            self.notional * self.cash_amount * self.df_d * float(self._norm_cdf(d2))
        )
        res = benchmark_price_digital_option(
            model=model,
            strike=strike,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="cash",
            cash_amount=self.cash_amount,
        )
        self.assertAlmostEqual(res["price"], manual, places=6)

    def test_heston_benchmark_raises_type_error(self) -> None:
        heston = HestonFXModel(
            spot_fx=self.spot_fx,
            kappa_ann=2.0,
            theta_ann=0.04,
            sigma_v_ann=0.2,
            rho=-0.3,
            domestic_rate_ann=self.rd,
            foreign_rate_ann=self.rf,
        )
        with self.assertRaises(TypeError):
            benchmark_price_digital_option(
                model=heston,
                strike=1.20,
                maturity_yrs=1.0,
                notional=1.0,
                option_type="call",
                payoff_type="cash",
            )

    def test_params_kwarg_matches_model(self) -> None:
        params = GarmanKohlhagenFXParams(
            spot_fx=self.spot_fx,
            fx_vol_ann=self.vol,
            domestic_rate_ann=self.rd,
            foreign_rate_ann=self.rf,
        )
        model_res = benchmark_price_digital_option(
            model=self.model,
            strike=1.20,
            maturity_yrs=1.0,
            notional=1.0,
            option_type="call",
            payoff_type="cash",
            cash_amount=1.0,
        )
        params_res = benchmark_price_digital_option(
            params=params,
            strike=1.20,
            maturity_yrs=1.0,
            notional=1.0,
            option_type="call",
            payoff_type="cash",
            cash_amount=1.0,
        )
        self.assertAlmostEqual(params_res["price"], model_res["price"], places=8)

    def test_zero_vol_intrinsic(self) -> None:
        flat = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.0,
            fx_vol_ann=0.0,
        )
        res = benchmark_price_digital_option(
            model=flat,
            strike=1.10,
            maturity_yrs=1.0,
            notional=100.0,
            option_type="call",
            payoff_type="cash",
            cash_amount=1.0,
        )
        self.assertAlmostEqual(res["price"], 100.0 * np.exp(-0.03), places=8)
        res_otm = benchmark_price_digital_option(
            model=flat,
            strike=1.30,
            maturity_yrs=1.0,
            notional=100.0,
            option_type="call",
            payoff_type="cash",
            cash_amount=1.0,
        )
        self.assertAlmostEqual(res_otm["price"], 0.0, places=8)
        res_asset = benchmark_price_digital_option(
            model=flat,
            strike=1.10,
            maturity_yrs=1.0,
            notional=100.0,
            option_type="call",
            payoff_type="asset",
        )
        self.assertAlmostEqual(res_asset["price"], 120.0, places=8)

    def test_invalid_payoff_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_price_digital_option(
                model=self.model,
                strike=1.20,
                maturity_yrs=1.0,
                notional=1.0,
                option_type="call",
                payoff_type="straddle",
            )

    def test_invalid_option_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            price_digital_option(
                model=self.model,
                strike=1.20,
                maturity_yrs=1.0,
                notional=1.0,
                option_type="digital",
                payoff_type="cash",
                n_paths=100,
            )

    def test_price_digital_option_returns_fx_terminal(self) -> None:
        res = price_digital_option(
            model=self.model,
            strike=1.20,
            maturity_yrs=self.maturity,
            notional=1.0,
            option_type="call",
            payoff_type="cash",
            cash_amount=1.0,
            n_paths=2000,
            random_type=RandomSequenceType.SOBOL,
            seed=7,
        )
        self.assertEqual(len(res["fx_terminal"]), 2000)

    def test_deep_itm_cash_call_approaches_discounted_cash(self) -> None:
        res = benchmark_price_digital_option(
            model=self.model,
            strike=0.50,
            maturity_yrs=self.maturity,
            notional=self.notional,
            option_type="call",
            payoff_type="cash",
            cash_amount=self.cash_amount,
        )
        upper = self.notional * self.cash_amount * self.df_d
        self.assertLess(res["price"], upper)
        self.assertGreater(res["price"], 0.99 * upper)

    def test_heston_mc_omits_benchmark_while_unexpected_error_surfaces(self) -> None:
        """Heston digital omits analytical benchmark; unexpected errors propagate."""
        heston = HestonFXModel(
            spot_fx=self.spot_fx,
            kappa_ann=2.0,
            theta_ann=0.04,
            sigma_v_ann=0.2,
            rho=-0.3,
            domestic_rate_ann=self.rd,
            foreign_rate_ann=self.rf,
        )
        res = price_digital_option(
            model=heston,
            strike=1.20,
            maturity_yrs=0.5,
            notional=1.0,
            option_type="call",
            payoff_type="cash",
            n_paths=64,
            n_steps=4,
            seed=5,
        )
        self.assertNotIn("analytical_benchmark_price", res)

        with (
            mock.patch(
                "xvasim.pricing_engine.benchmark_price_digital_option",
                side_effect=RuntimeError("unexpected digital failure"),
            ),
            self.assertRaises(RuntimeError),
        ):
            price_digital_option(
                model=self.model,
                strike=1.20,
                maturity_yrs=0.5,
                notional=1.0,
                option_type="call",
                payoff_type="cash",
                n_paths=64,
                n_steps=4,
                seed=5,
            )

    @staticmethod
    def _norm_cdf(z: float) -> float:
        """Standard normal CDF."""
        import math

        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


if __name__ == "__main__":
    unittest.main()
