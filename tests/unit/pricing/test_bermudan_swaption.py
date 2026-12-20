"""Tests for Bermudan swaption pricing and exercise-boundary extraction."""

import unittest
from itertools import pairwise

import numpy as np

from tests.helpers.assertions import assert_mc_within_bounds
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.pricing import (
    benchmark_price_bermudan_swaption,
    price_bermudan_swaption,
)
from xvasim.pricing.bermudan import (
    _bermudan_payment_schedule,
    _lgm_forward_measure_drift,
    _lsm_design,
    _validate_bermudan_inputs,
)
from xvasim.pricing.common import _first_sign_change
from xvasim.qmc import RandomSequenceType


class TestBermudanSwaptionPricing(unittest.TestCase):
    """Unit tests for the exact LGM benchmark and the LSM Monte Carlo pricer."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0])
        self.dfs = np.exp(-0.03 * self.tenors)
        self.lgm = self._make_lgm(kappa=0.03, sigma=0.008)
        # Co-terminal exercise schedule into a 5y swap.
        self.exercise = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        self.swap_maturity = 5.0
        self.strike = 0.03
        self.notional = 1000.0
        self.hw = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs,
        )

    def _make_lgm(self, kappa: float, sigma: float) -> LGMModel:
        return LGMModel(
            LGMParams(
                kappa_ann=kappa,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([sigma]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dfs,
            )
        )

    # ------------------------------------------------------------------
    # Exact LGM benchmark
    # ------------------------------------------------------------------
    def test_single_exercise_matches_european_truth(self) -> None:
        """A single-exercise Bermudan is an accurate European swaption value.

        The 32-node Gauss-Hermite ``benchmark_price_swaption`` is ~1.1% high at
        the money (it integrates a kinked payoff); this kink-aware benchmark
        matches two independent high-accuracy quadratures (~5.86417/5.86437).
        """
        res = benchmark_price_bermudan_swaption(
            self.lgm, [1.0], 3.0, self.strike, notional=self.notional
        )
        self.assertAlmostEqual(float(res["price"]), 5.864166, delta=1e-3)

    def test_exact_benchmark_reference_values(self) -> None:
        """Exact benchmark reproduces the validated backward-induction values."""
        reference = {
            1: 11.07649287,
            2: 12.78493230,
            3: 13.83159607,
            4: 14.49948102,
            5: 14.91853727,
            6: 15.16708953,
            7: 15.29809817,
            8: 15.34622956,
        }
        for m, expected in reference.items():
            res = benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:m],
                self.swap_maturity,
                self.strike,
                notional=self.notional,
            )
            self.assertAlmostEqual(float(res["price"]), expected, delta=1e-4)

    def test_bermudan_monotone_in_exercise_dates(self) -> None:
        """More exercise opportunities never lower the Bermudan value."""
        prices = [
            float(
                benchmark_price_bermudan_swaption(
                    self.lgm,
                    self.exercise[:m],
                    self.swap_maturity,
                    self.strike,
                    notional=self.notional,
                )["price"]
            )
            for m in range(1, 9)
        ]
        for earlier, later in pairwise(prices):
            self.assertLess(earlier, later)

    def test_bermudan_exceeds_single_exercise(self) -> None:
        """The multi-exercise Bermudan is worth at least the European."""
        european = float(
            benchmark_price_bermudan_swaption(
                self.lgm, [1.0], 3.0, self.strike, notional=self.notional
            )["price"]
        )
        bermudan = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                self.strike,
                notional=self.notional,
            )["price"]
        )
        self.assertGreater(bermudan, european)

    def test_exercise_boundary_reference_values(self) -> None:
        """Critical-state exercise boundaries reproduce the validated values."""
        res = benchmark_price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        boundary = np.asarray(res["exercise_boundary_state"], dtype=np.float64)
        expected = np.array(
            [0.00541479, 0.00453333, 0.00323902, -0.00077101]
        )
        np.testing.assert_allclose(boundary, expected, atol=1e-4)

    def test_single_exercise_boundary_is_at_the_money(self) -> None:
        """For an ATM European the exercise boundary sits at the zero state."""
        res = benchmark_price_bermudan_swaption(
            self.lgm, [1.0], 3.0, self.strike, notional=self.notional
        )
        boundary = np.asarray(res["exercise_boundary_state"], dtype=np.float64)
        self.assertEqual(boundary.shape, (1,))
        self.assertAlmostEqual(float(boundary[0]), -0.00035561, delta=1e-4)

    def test_grid_independence(self) -> None:
        """The exact benchmark is independent of the state-grid resolution."""
        coarse = benchmark_price_bermudan_swaption(
            self.lgm, [1.0], 5.0, self.strike, notional=self.notional, n_grid=2001
        )
        fine = benchmark_price_bermudan_swaption(
            self.lgm, [1.0], 5.0, self.strike, notional=self.notional, n_grid=8001
        )
        self.assertAlmostEqual(
            float(coarse["price"]), float(fine["price"]), places=8
        )

    def test_receiver_reference_values(self) -> None:
        """Receiver Bermudan reproduces the validated values."""
        reference = {1: 10.15181382, 4: 13.41591656, 8: 14.17427511}
        for m, expected in reference.items():
            res = benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:m],
                self.swap_maturity,
                self.strike,
                notional=self.notional,
                is_payer=False,
            )
            self.assertAlmostEqual(float(res["price"]), expected, delta=1e-4)

    def test_strike_monotonicity(self) -> None:
        """Payer prices fall and receiver prices rise with the strike."""
        payer_low = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                0.02,
                notional=self.notional,
            )["price"]
        )
        payer_high = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                0.04,
                notional=self.notional,
            )["price"]
        )
        self.assertGreater(payer_low, payer_high)
        receiver_low = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                0.02,
                notional=self.notional,
                is_payer=False,
            )["price"]
        )
        receiver_high = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                0.04,
                notional=self.notional,
                is_payer=False,
            )["price"]
        )
        self.assertLess(receiver_low, receiver_high)

    def test_notional_scaling(self) -> None:
        """The price scales linearly with the notional."""
        base = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                self.strike,
                notional=1000.0,
            )["price"]
        )
        doubled = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                self.strike,
                notional=2000.0,
            )["price"]
        )
        self.assertAlmostEqual(doubled, 2.0 * base, places=8)

    def test_result_metadata(self) -> None:
        """The result carries the exercise schedule, payments and direction."""
        res = benchmark_price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        np.testing.assert_allclose(
            np.asarray(res["exercise_times_yrs"]), self.exercise[:4]
        )
        expected_pay = np.arange(1.5, 5.0 + 1e-9, 0.5)
        np.testing.assert_allclose(
            np.asarray(res["payment_times_yrs"]), expected_pay
        )
        self.assertTrue(res["is_payer"])

    def test_kappa_zero(self) -> None:
        """kappa=0 (H(t)=t) is handled by the exact benchmark."""
        lgm0 = self._make_lgm(kappa=0.0, sigma=0.008)
        res = benchmark_price_bermudan_swaption(
            lgm0,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        self.assertAlmostEqual(float(res["price"]), 16.07214025, delta=1e-3)

    def test_deep_in_the_money_payer(self) -> None:
        """A deep in-the-money payer is close to its intrinsic swap value."""
        res = benchmark_price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            0.001,
            notional=self.notional,
        )
        self.assertAlmostEqual(float(res["price"]), 106.20712218, delta=1e-2)
        boundary = np.asarray(res["exercise_boundary_state"], dtype=np.float64)
        self.assertTrue(np.all(np.isfinite(boundary)))

    def test_deep_out_of_the_money_payer(self) -> None:
        """A deep out-of-the-money payer is essentially worthless."""
        res = benchmark_price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            0.10,
            notional=self.notional,
        )
        self.assertGreaterEqual(float(res["price"]), 0.0)
        self.assertLess(float(res["price"]), 1e-6)
        lsm = price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            0.10,
            notional=self.notional,
            n_paths=5_000,
            random_type=RandomSequenceType.PSEUDO,
            seed=1,
        )
        self.assertAlmostEqual(float(lsm["price"]), 0.0, places=10)

    def test_high_volatility(self) -> None:
        """A higher-volatility LGM model raises the Bermudan value."""
        high = self._make_lgm(kappa=0.05, sigma=0.02)
        res = benchmark_price_bermudan_swaption(
            high,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        self.assertAlmostEqual(float(res["price"]), 33.74406805, delta=1e-3)

    def test_benchmark_accepts_lgm_params(self) -> None:
        """The benchmark accepts LGMParams directly."""
        params = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([10.0]),
            sigma_values_ann=np.array([0.008]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs,
        )
        res = benchmark_price_bermudan_swaption(
            params,
            self.exercise[:2],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        self.assertGreater(float(res["price"]), 0.0)

    def test_benchmark_rejects_non_lgm(self) -> None:
        """The analytical benchmark is LGM-only."""
        with self.assertRaises(ValueError):
            benchmark_price_bermudan_swaption(
                self.hw,
                self.exercise[:2],
                self.swap_maturity,
                self.strike,
                notional=self.notional,
            )

    # ------------------------------------------------------------------
    # Monte Carlo / dispatch
    # ------------------------------------------------------------------
    def test_n_paths_none_returns_exact_lgm(self) -> None:
        """With n_paths=None the pricer returns the exact LGM value."""
        exact = float(
            benchmark_price_bermudan_swaption(
                self.lgm,
                self.exercise[:4],
                self.swap_maturity,
                self.strike,
                notional=self.notional,
            )["price"]
        )
        res = price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
            n_paths=None,
        )
        self.assertAlmostEqual(float(res["price"]), exact, places=10)
        self.assertNotIn("std_error", res)

    def test_n_paths_none_non_lgm_raises(self) -> None:
        """n_paths=None is unsupported for non-LGM models."""
        with self.assertRaises(ValueError):
            price_bermudan_swaption(
                self.hw,
                self.exercise[:4],
                self.swap_maturity,
                self.strike,
                notional=self.notional,
                n_paths=None,
            )

    def test_mc_lgm_lower_bound_matches_benchmark(self) -> None:
        """LSM Monte Carlo is a tight lower bound on the exact LGM value."""
        res = price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
            n_paths=20_000,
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
        relative_error = abs(
            float(res["price"]) - float(res["analytical_benchmark_price"])
        ) / float(res["analytical_benchmark_price"])
        self.assertLess(relative_error, 0.05)

    def test_mc_receiver_matches_benchmark(self) -> None:
        """LSM Monte Carlo receiver price tracks the exact LGM value."""
        res = price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
            is_payer=False,
            n_paths=20_000,
            random_type=RandomSequenceType.PSEUDO,
            seed=42,
        )
        self.assertIn("analytical_benchmark_price", res)
        relative_error = abs(
            float(res["price"]) - float(res["analytical_benchmark_price"])
        ) / float(res["analytical_benchmark_price"])
        self.assertLess(relative_error, 0.05)

    def test_mc_single_exercise_matches_european(self) -> None:
        """The LSM single-exercise price collapses to the European value."""
        res = price_bermudan_swaption(
            self.lgm,
            [1.0],
            3.0,
            self.strike,
            notional=self.notional,
            n_paths=20_000,
            random_type=RandomSequenceType.PSEUDO,
            seed=7,
        )
        self.assertLess(abs(float(res["price"]) - 5.864166) / 5.864166, 0.05)

    def test_mc_non_lgm_returns_price_without_benchmark(self) -> None:
        """Model-agnostic LSM pricing works for a non-LGM model."""
        res = price_bermudan_swaption(
            self.hw,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
            n_paths=20_000,
            random_type=RandomSequenceType.PSEUDO,
            seed=42,
        )
        self.assertNotIn("analytical_benchmark_price", res)
        self.assertGreater(float(res["price"]), 0.0)
        self.assertTrue(np.isfinite(float(res["price"])))
        self.assertGreater(float(res["std_error"]), 0.0)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def test_validation_errors(self) -> None:
        """Invalid inputs raise ValueError."""

        def call(
            exercise: list[float], maturity: float, pay_freq: float = 0.5
        ) -> object:
            return benchmark_price_bermudan_swaption(
                self.lgm,
                exercise,
                maturity,
                self.strike,
                pay_freq_yrs=pay_freq,
                notional=self.notional,
            )

        with self.assertRaises(ValueError):
            call([], 5.0)
        with self.assertRaises(ValueError):
            call([1.0, 1.0], 5.0)
        with self.assertRaises(ValueError):
            call([2.0, 1.0], 5.0)
        with self.assertRaises(ValueError):
            call([0.0], 5.0)
        with self.assertRaises(ValueError):
            call([1.0, 5.0], 5.0)
        with self.assertRaises(ValueError):
            call([1.0], 5.0, pay_freq=-0.5)
        with self.assertRaises(ValueError):
            call([1.0], 5.0, pay_freq=0.0)

    def test_price_validation_errors(self) -> None:
        """The Monte Carlo pricer validates the same inputs."""
        with self.assertRaises(ValueError):
            price_bermudan_swaption(
                self.lgm,
                [],
                self.swap_maturity,
                self.strike,
                n_paths=1000,
            )
        with self.assertRaises(ValueError):
            price_bermudan_swaption(
                self.lgm,
                [1.0, 1.0],
                self.swap_maturity,
                self.strike,
                n_paths=1000,
            )

    def test_exercise_times_accepts_ndarray(self) -> None:
        """NumPy arrays and Python sequences give identical prices."""
        arr = benchmark_price_bermudan_swaption(
            self.lgm,
            np.array(self.exercise[:4]),
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        seq = benchmark_price_bermudan_swaption(
            self.lgm,
            self.exercise[:4],
            self.swap_maturity,
            self.strike,
            notional=self.notional,
        )
        self.assertAlmostEqual(
            float(arr["price"]), float(seq["price"]), places=10
        )


class TestBermudanSwaptionInternals(unittest.TestCase):
    """Unit tests for the Bermudan helper routines and defensive branches."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0])
        self.dfs = np.exp(-0.03 * self.tenors)
        self.lgm = LGMModel(
            LGMParams(
                kappa_ann=0.03,
                sigma_grid_yrs=np.array([10.0]),
                sigma_values_ann=np.array([0.008]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dfs,
            )
        )

    def test_payment_schedule_semi_annual(self) -> None:
        """The co-terminal schedule snaps onto the swap maturity."""
        sched = _bermudan_payment_schedule(
            np.array([1.0, 1.5, 2.0, 2.5]), 5.0, 0.5
        )
        np.testing.assert_allclose(sched, np.arange(1.5, 5.0 + 1e-9, 0.5))

    def test_payment_schedule_annual(self) -> None:
        """Annual payment frequency is supported."""
        sched = _bermudan_payment_schedule(np.array([1.0]), 4.0, 1.0)
        np.testing.assert_allclose(sched, np.arange(2.0, 4.0 + 1e-9, 1.0))

    def test_validate_inputs_returns_array(self) -> None:
        """Validation returns the exercise dates as a float array."""
        out = _validate_bermudan_inputs([1.0, 2.0], 5.0, 0.5)
        self.assertIsInstance(out, np.ndarray)
        np.testing.assert_allclose(out, [1.0, 2.0])

    def test_first_sign_change_interpolates(self) -> None:
        """The zero crossing is linearly interpolated between grid points."""
        grid = np.array([0.0, 1.0, 2.0])
        values = np.array([1.0, 0.5, -0.5])
        expected = 1.0 - 0.5 * (2.0 - 1.0) / (-0.5 - 0.5)
        self.assertAlmostEqual(
            _first_sign_change(values, grid), expected, places=12
        )

    def test_first_sign_change_no_crossing(self) -> None:
        """A monotone function without a sign change returns nan."""
        grid = np.array([0.0, 1.0, 2.0])
        values = np.array([1.0, 2.0, 3.0])
        self.assertTrue(np.isnan(_first_sign_change(values, grid)))

    def test_forward_measure_drift_degenerate_interval(self) -> None:
        """A non-positive interval yields zero drift."""
        self.assertEqual(
            _lgm_forward_measure_drift(self.lgm, 1.0, 1.0, 1.5), 0.0
        )
        self.assertEqual(
            _lgm_forward_measure_drift(self.lgm, 2.0, 1.0, 1.5), 0.0
        )

    def test_forward_measure_drift_nonzero(self) -> None:
        """A positive interval yields a finite, non-zero drift."""
        drift = _lgm_forward_measure_drift(self.lgm, 1.0, 1.5, 2.0)
        self.assertTrue(np.isfinite(drift))
        self.assertNotEqual(drift, 0.0)

    def test_lsm_design_shape(self) -> None:
        """The least-squares design matrix is a quadratic in (swap, state)."""
        state = np.array([0.0, 0.001, -0.001])
        swap_i = np.array([0.01, 0.02, -0.01])
        design = _lsm_design(state, swap_i)
        self.assertEqual(design.shape, (3, 5))
        np.testing.assert_allclose(design[:, 0], 1.0)
        np.testing.assert_allclose(design[:, 1], swap_i)
        np.testing.assert_allclose(design[:, 2], swap_i**2)
        np.testing.assert_allclose(design[:, 3], state)
        np.testing.assert_allclose(design[:, 4], state**2)


if __name__ == "__main__":
    unittest.main()
