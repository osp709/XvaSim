"""Statistical benchmark tests comparing Monte Carlo convergence vs analytical solutions."""

import unittest

import numpy as np
import pytest

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.credit.cir import CIRHazardRateModel
from xvasim.models.fx.garman_kohlhagen import GarmanKohlhagenFXModel
from xvasim.models.inflation.black_inflation import BlackInflationModel
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.pricing_engine import (
    OptionType,
    price_bermudan_swaption,
    price_cap_floor,
    price_consumer_price_index_option,
    price_credit_default_swap,
    price_digital_option,
    price_foreign_exchange_option,
    price_forward_rate_agreement,
    price_interest_rate_swap,
    price_stir_future,
    price_swaption,
    price_year_on_year_inflation_swap,
    price_zero_coupon_inflation_swap,
)
from xvasim.qmc import RandomSequenceType


@pytest.mark.benchmark
class TestAnalyticalVsMonteCarloBenchmarks(unittest.TestCase):
    """Convergence benchmark tests verifying Monte Carlo convergence within 3.5 std errors."""

    def test_irs_convergence_benchmark(self) -> None:
        """Verify IRS MC convergence vs exact analytical benchmark."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0])
        dfs = np.exp(-0.03 * tenors)
        hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=tenors,
            discount_factors=dfs,
        )

        res = price_interest_rate_swap(
            model=hw,
            fixed_rate_ann=0.03,
            tenor_yrs=5.0,
            is_payer=True,
            n_paths=500,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_fx_option_convergence_benchmark(self) -> None:
        """Verify FX option MC convergence vs Garman-Kohlhagen closed form."""
        gk = GarmanKohlhagenFXModel(
            spot_fx=1.15,
            fx_vol_ann=0.12,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.015,
        )
        res = price_foreign_exchange_option(
            params=gk,
            strike=1.15,
            maturity_yrs=1.0,
            notional=1.0,
            option_type=OptionType.CALL,
            n_paths=500,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            float(res["price"]),
            float(res["std_error"]),
            float(res["analytical_benchmark_price"]),
            num_std=3.5,
        )

    def test_cpi_option_convergence_benchmark(self) -> None:
        """Verify CPI option MC convergence vs Black analytical formula."""
        tenors = np.array([0.0, 1.0, 5.0])
        nom_dfs = np.exp(-0.035 * tenors)
        real_dfs = np.exp(-0.015 * tenors)
        black = BlackInflationModel(
            nominal_discount_curve_yrs=tenors,
            nominal_discount_factors=nom_dfs,
            real_discount_curve_yrs=tenors,
            real_discount_factors=real_dfs,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
        )

        res = price_consumer_price_index_option(
            model=black,
            strike_rate_ann=0.020,
            maturity_yrs=5.0,
            option_type=OptionType.CALL,
            notional=1000.0,
            n_paths=500,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_zcis_convergence_benchmark(self) -> None:
        """Verify Zero-Coupon Inflation Swap MC convergence vs analytical benchmark."""
        tenors = np.array([0.0, 1.0, 5.0])
        nom_dfs = np.exp(-0.035 * tenors)
        real_dfs = np.exp(-0.015 * tenors)
        black = BlackInflationModel(
            nominal_discount_curve_yrs=tenors,
            nominal_discount_factors=nom_dfs,
            real_discount_curve_yrs=tenors,
            real_discount_factors=real_dfs,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
        )

        res = price_zero_coupon_inflation_swap(
            model=black,
            strike_rate_ann=0.020,
            maturity_yrs=5.0,
            notional=1000.0,
            n_paths=500,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_yoy_inflation_swap_convergence_benchmark(self) -> None:
        """Verify Year-on-Year inflation swap MC convergence vs analytical benchmark."""
        tenors = np.array([0.0, 1.0, 2.0, 3.0])
        nom_dfs = np.exp(-0.035 * tenors)
        real_dfs = np.exp(-0.015 * tenors)
        black = BlackInflationModel(
            nominal_discount_curve_yrs=tenors,
            nominal_discount_factors=nom_dfs,
            real_discount_curve_yrs=tenors,
            real_discount_factors=real_dfs,
            base_cpi=100.0,
            cpi_vol_ann=0.02,
        )

        res = price_year_on_year_inflation_swap(
            model=black,
            fixed_rate_ann=0.010,
            payment_times_yrs=[1.0, 2.0, 3.0],
            notional=1000.0,
            n_paths=1000,
            n_steps_per_year=12,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_fra_convergence_benchmark(self) -> None:
        """Verify FRA MC convergence vs the analytical forward-rate benchmark."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
        dfs = np.exp(-0.03 * tenors)
        hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=tenors,
            discount_factors=dfs,
        )
        res = price_forward_rate_agreement(
            model=hw,
            fixed_rate_ann=0.032,
            start_yrs=1.0,
            end_yrs=2.0,
            notional=10000.0,
            n_paths=1000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_swaption_convergence_benchmark(self) -> None:
        """Verify LGM swaption MC convergence vs the exact Gaussian benchmark."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
        dfs = np.exp(-0.03 * tenors)
        lgm = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=tenors,
                discount_factors=dfs,
            )
        )
        res = price_swaption(
            model=lgm,
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
            n_paths=1000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_bermudan_swaption_convergence_benchmark(self) -> None:
        """Verify LSM Bermudan MC is a tight lower bound on the exact LGM value."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
        dfs = np.exp(-0.03 * tenors)
        lgm = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=tenors,
                discount_factors=dfs,
            )
        )
        res = price_bermudan_swaption(
            model=lgm,
            exercise_times_yrs=[1.0, 1.5, 2.0, 2.5],
            swap_maturity_yrs=5.0,
            fixed_rate_ann=0.03,
            notional=1000.0,
            n_paths=20000,
            random_type=RandomSequenceType.PSEUDO,
            seed=42,
        )
        self.assertIn("analytical_benchmark_price", res)
        assert_mc_within_bounds(
            float(res["price"]),
            float(res["std_error"]),
            float(res["analytical_benchmark_price"]),
            num_std=3.5,
            relative_tol=0.05,
        )

    def test_cds_convergence_benchmark(self) -> None:
        """Verify CDS MC convergence vs the analytical survival-curve benchmark."""
        credit = CIRHazardRateModel(
            kappa_ann=0.5,
            theta_ann=0.03,
            sigma_ann=0.10,
            lambda_0_ann=0.02,
        )
        res = price_credit_default_swap(
            model=credit,
            coupon_rate_ann=0.02,
            maturity_yrs=5.0,
            notional=1000.0,
            n_paths=5000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_cap_floor_convergence_benchmark(self) -> None:
        """Verify LGM cap MC convergence vs the exact Gauss-Hermite benchmark."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
        dfs = np.exp(-0.03 * tenors)
        lgm = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=tenors,
                discount_factors=dfs,
            )
        )
        res = price_cap_floor(
            model=lgm,
            last_maturity_yrs=2.0,
            strike_rate_ann=0.03,
            direction="cap",
            notional=1000.0,
            n_paths=1000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_stir_future_convergence_benchmark(self) -> None:
        """Verify LGM STIR future MC convergence vs the exact convexity benchmark."""
        tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
        dfs = np.exp(-0.03 * tenors)
        lgm = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=tenors,
                discount_factors=dfs,
            )
        )
        res = price_stir_future(
            model=lgm,
            maturity_yrs=1.0,
            index_tenor_yrs=0.25,
            n_paths=10000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )
        assert_mc_within_bounds(
            res["price"],
            res["std_error"],
            res["analytical_benchmark_price"],
            num_std=3.5,
        )

    def test_fx_digital_convergence_benchmark(self) -> None:
        """Verify FX cash-or-nothing digital MC convergence vs the closed form."""
        gk = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.01,
            fx_vol_ann=0.15,
        )
        res = price_digital_option(
            model=gk,
            strike=1.20,
            maturity_yrs=1.0,
            notional=1000.0,
            option_type=OptionType.CALL,
            payoff_type="cash",
            cash_amount=2.0,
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


if __name__ == "__main__":
    unittest.main()
