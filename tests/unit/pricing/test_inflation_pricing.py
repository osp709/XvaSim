"""Tests for Inflation Derivative pricing engines."""

import unittest

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.inflation.black_inflation import BlackInflationModel
from xvasim.models.inflation.jarrow_yildirim import JarrowYildirimModel
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel
from xvasim.models.ir.vasicek import VasicekModel
from xvasim.pricing_engine import (
    OptionType,
    benchmark_price_consumer_price_index_option,
    benchmark_price_year_on_year_inflation_swap,
    benchmark_price_zero_coupon_inflation_swap,
    price_consumer_price_index_option,
    price_year_on_year_inflation_swap,
    price_zero_coupon_inflation_swap,
)
from xvasim.qmc import RandomSequenceType


class TestInflationPricing(unittest.TestCase):
    """Unit tests for Zero-Coupon, YoY Inflation Swaps, and CPI Options."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
        self.nom_dfs = np.exp(-0.035 * self.tenors)
        self.real_dfs = np.exp(-0.015 * self.tenors)

        self.black_model = BlackInflationModel(
            nominal_discount_curve_yrs=self.tenors,
            nominal_discount_factors=self.nom_dfs,
            real_discount_curve_yrs=self.tenors,
            real_discount_factors=self.real_dfs,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
        )

        nom_hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.nom_dfs,
        )
        real_hw = HullWhite1FModel(
            a_ann=0.02,
            sigma_ann=0.008,
            discount_curve_yrs=self.tenors,
            discount_factors=self.real_dfs,
        )
        corr = np.array(
            [
                [1.0, 0.4, 0.2],
                [0.4, 1.0, -0.1],
                [0.2, -0.1, 1.0],
            ]
        )
        self.jy_model = JarrowYildirimModel(
            nominal_ir_model=nom_hw,
            real_ir_model=real_hw,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
            correlation_matrix=corr,
        )

    def test_zero_coupon_swap_pricing(self) -> None:
        """Verify MC and benchmark pricing of zero-coupon inflation swaps."""
        bm = benchmark_price_zero_coupon_inflation_swap(
            model=self.black_model,
            strike_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1000.0,
        )
        self.assertIn("price", bm)

        res = price_zero_coupon_inflation_swap(
            model=self.black_model,
            strike_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1000.0,
            n_paths=300,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        self.assertIn("price", res)
        self.assertIn("analytical_benchmark_price", res)
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_cpi_option_pricing(self) -> None:
        """Verify MC and benchmark pricing of CPI caplets and floorlets."""
        bm_caplet = benchmark_price_consumer_price_index_option(
            model=self.black_model,
            strike_rate_ann=0.020,
            maturity_yrs=5.0,
            option_type=OptionType.CALL,
            notional=1000.0,
        )
        self.assertGreater(bm_caplet["price"], 0.0)

        bm_floorlet = benchmark_price_consumer_price_index_option(
            model=self.black_model,
            strike_rate_ann=0.020,
            maturity_yrs=5.0,
            option_type="put",
            notional=1000.0,
        )
        self.assertGreater(bm_floorlet["price"], 0.0)

        res = price_consumer_price_index_option(
            model=self.black_model,
            strike_rate_ann=0.020,
            maturity_yrs=5.0,
            option_type=OptionType.CALL,
            notional=1000.0,
            n_paths=300,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

        # MC pricing with put option
        res_put = price_consumer_price_index_option(
            model=self.black_model,
            strike_rate_ann=0.020,
            maturity_yrs=5.0,
            option_type="put",
            notional=1000.0,
            n_paths=300,
            seed=42,
        )
        self.assertIn("price", res_put)

    def test_yoy_inflation_swap_pricing(self) -> None:
        """Verify Year-on-Year (YoY) inflation swap pricing."""
        res = price_year_on_year_inflation_swap(
            model=self.black_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0, 3.0],
            notional=1000.0,
            n_paths=200,
            seed=42,
        )
        self.assertIn("price", res)
        self.assertIn("analytical_benchmark_price", res)
        self.assertGreater(res["fair_swap_rate"], 0.0)

        # MC pricing with different parameters
        res2 = price_year_on_year_inflation_swap(
            model=self.black_model,
            fixed_rate_ann=0.025,
            payment_times_yrs=[1.0, 2.0, 3.0],
            notional=1000.0,
            n_paths=200,
            seed=43,
        )
        self.assertIn("price", res2)

    def test_benchmark_year_on_year_black_exact(self) -> None:
        """Verify the Black-model YoY benchmark against closed-form forward CPI."""
        pay_times = [1.0, 2.0]
        strike = 0.02
        notional = 100.0
        res = benchmark_price_year_on_year_inflation_swap(
            model=self.black_model,
            fixed_rate_ann=strike,
            payment_times_yrs=pay_times,
            notional=notional,
        )

        times = [0.0, *pay_times]
        fc = {t: self.black_model.forward_cpi(t) for t in times}
        pn = {t: self.black_model.interpolate_nominal_df(t) for t in times}

        float_sum = 0.0
        weight_sum = 0.0
        expected = 0.0
        prev = 0.0
        for t in pay_times:
            float_pv = pn[t] * (fc[t] / max(fc[prev], 1e-18) - 1.0)
            weight = (t - prev) * pn[t]
            float_sum += float_pv
            weight_sum += weight
            expected += float_pv - strike * weight
            prev = t

        self.assertAlmostEqual(res["price"], float(notional * expected), places=12)
        self.assertAlmostEqual(
            res["fair_swap_rate"], float(float_sum / weight_sum), places=12
        )
        self.assertEqual(len(res["period_cash_flows"]), len(pay_times))
        self.assertAlmostEqual(
            float(sum(res["period_cash_flows"])), float(notional * expected), places=12
        )

    def test_benchmark_year_on_year_jy_mc(self) -> None:
        """Verify the JY YoY benchmark converges to the Monte Carlo price."""
        res = price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0],
            notional=1.0,
            n_paths=150_000,
            n_steps_per_year=12,
            seed=1234,
            random_type=RandomSequenceType.PSEUDO,
        )
        self.assertIn("analytical_benchmark_price", res)
        self.assertGreater(res["fair_swap_rate"], 0.0)
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_benchmark_year_on_year_structure(self) -> None:
        """Verify structural properties of the YoY benchmark result."""
        # Empty payment schedule
        empty = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model, fixed_rate_ann=0.02, payment_times_yrs=[]
        )
        self.assertEqual(empty["price"], 0.0)
        self.assertEqual(empty["period_cash_flows"], [])
        self.assertEqual(empty["fair_swap_rate"], 0.0)

        # Payer / receiver symmetry and notional scaling
        payer = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0],
            notional=100.0,
            is_payer=True,
        )
        receiver = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0],
            notional=100.0,
            is_payer=False,
        )
        self.assertAlmostEqual(payer["price"] + receiver["price"], 0.0, places=12)
        self.assertAlmostEqual(
            benchmark_price_year_on_year_inflation_swap(
                model=self.jy_model,
                fixed_rate_ann=0.02,
                payment_times_yrs=[1.0, 2.0],
                notional=250.0,
                is_payer=True,
            )["price"],
            2.5 * payer["price"],
            places=12,
        )

        # Single-period swap
        single = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[2.0],
        )
        self.assertEqual(len(single["period_cash_flows"]), 1)

    def test_benchmark_year_on_year_zero_length_period(self) -> None:
        """Verify zero-length periods contribute nothing to the YoY benchmark."""
        dup = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 1.0],
        )
        single = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0],
        )
        self.assertEqual(len(dup["period_cash_flows"]), 2)
        self.assertEqual(dup["period_cash_flows"][1], 0.0)
        self.assertAlmostEqual(dup["price"], single["price"], places=12)

    def test_benchmark_year_on_year_lgm_drivers(self) -> None:
        """Verify the JY YoY benchmark supports LGM real-rate drivers."""
        grid = np.array([0.0, 5.0, 10.0])
        nom_lgm = LGMModel(
            kappa_ann=0.03,
            sigma_grid_yrs=grid,
            sigma_values_ann=np.array([0.01, 0.01, 0.01]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.nom_dfs,
        )
        real_lgm = LGMModel(
            kappa_ann=0.02,
            sigma_grid_yrs=grid,
            sigma_values_ann=np.array([0.008, 0.008, 0.008]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.real_dfs,
        )
        jy_lgm = JarrowYildirimModel(
            nominal_ir_model=nom_lgm,
            real_ir_model=real_lgm,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
            correlation_matrix=self.jy_model.correlation_matrix,
        )
        res = benchmark_price_year_on_year_inflation_swap(
            model=jy_lgm,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0],
            notional=10.0,
        )
        self.assertGreater(res["fair_swap_rate"], 0.0)
        # Constant-vol LGM drivers should reproduce the Hull-White benchmark closely
        hw_res = benchmark_price_year_on_year_inflation_swap(
            model=self.jy_model,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0],
            notional=10.0,
        )
        self.assertAlmostEqual(res["price"], hw_res["price"], places=5)

    def test_benchmark_year_on_year_zero_mean_reversion(self) -> None:
        """Verify the B-kernel degenerates correctly for zero mean reversion."""
        grid = np.array([0.0, 5.0])
        real_lgm = LGMModel(
            kappa_ann=0.0,
            sigma_grid_yrs=grid,
            sigma_values_ann=np.array([0.008, 0.008]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.real_dfs,
        )
        jy_z = JarrowYildirimModel(
            nominal_ir_model=self.jy_model.nominal_ir_model,
            real_ir_model=real_lgm,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
            correlation_matrix=self.jy_model.correlation_matrix,
        )
        res = benchmark_price_year_on_year_inflation_swap(
            model=jy_z,
            fixed_rate_ann=0.02,
            payment_times_yrs=[1.0, 2.0],
        )
        self.assertIsInstance(res["price"], float)
        self.assertGreater(res["fair_swap_rate"], 0.0)

    def test_benchmark_year_on_year_unsupported_driver(self) -> None:
        """Verify unsupported real-rate drivers raise a clear error."""
        vasicek_real = VasicekModel(
            discount_curve_yrs=self.tenors, discount_factors=self.real_dfs
        )
        jy_bad = JarrowYildirimModel(
            nominal_ir_model=self.jy_model.nominal_ir_model,
            real_ir_model=vasicek_real,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
        )
        with self.assertRaises(ValueError):
            benchmark_price_year_on_year_inflation_swap(
                model=jy_bad, fixed_rate_ann=0.02, payment_times_yrs=[1.0, 2.0]
            )
        with self.assertRaises(TypeError):
            benchmark_price_year_on_year_inflation_swap(
                model=object(),  # type: ignore[arg-type]
                fixed_rate_ann=0.02,
                payment_times_yrs=[1.0, 2.0],
            )


if __name__ == "__main__":
    unittest.main()
