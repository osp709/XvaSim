"""Tests for the Two-Factor Linear Gauss-Markov (LGM) interest rate model."""

import unittest
from itertools import pairwise

import numpy as np

from xvasim.models.ir.lgm import LGMModel, LGMParams, _lgm_swaption_price_normal_helper
from xvasim.models.ir.two_factor_lgm import TwoFactorLGM, TwoFactorLGMParams
from xvasim.qmc import RandomSequenceType


class TestTwoFactorLGM(unittest.TestCase):
    """Unit tests for the two-factor LGM interest rate model."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 30.0])
        self.dfs = np.exp(-0.03 * self.tenors)
        self.sigma_grid = np.array([1.0, 3.0, 5.0, 10.0])
        self.sigma_values_ann = np.array(
            [[0.010, 0.012, 0.011, 0.013], [0.008, 0.009, 0.007, 0.010]]
        )
        self.kappa = 0.03

        self.model = TwoFactorLGM(
            params=TwoFactorLGMParams(
                kappa_ann=self.kappa,
                sigma_grid_yrs=self.sigma_grid,
                sigma_values_ann=self.sigma_values_ann,
                discount_curve_yrs=self.tenors,
                discount_factors=self.dfs,
            ),
        )

    def _expected_two_factor_zeta(self, t: float, factor_idx: int) -> float:
        """Independent numerical integration of the Gaussian accumulated variance.

        Uses the exact Gaussian integral :math:`\\int_0^t \\sigma_j^2(u) e^{-2\\kappa(t-u)} du`
        evaluated per volatility segment, without reusing the model internals.
        """
        if t <= 0.0:
            return 0.0
        kappa = self.kappa
        grid = np.asarray(self.sigma_grid, dtype=np.float64)
        values = np.asarray(self.sigma_values_ann, dtype=np.float64)
        row = values[factor_idx]
        bounds = [0.0, *[float(g) for g in grid], float(t)]
        total = 0.0
        decay = 2.0 * kappa
        for a, b in pairwise(bounds):
            seg_start = float(a)
            seg_end = min(float(b), float(t))
            if seg_end <= seg_start:
                continue
            idx = min(int(np.searchsorted(grid, seg_start, side="right")), len(grid) - 1)
            sig_sq = float(row[idx]) ** 2
            total += sig_sq * (
                np.exp(-decay * (float(t) - seg_end))
                - np.exp(-decay * (float(t) - seg_start))
            ) / decay
        return float(total)

    def test_init_missing_arguments_raises(self) -> None:
        """Initializing without params or without all required arrays raises."""
        with self.assertRaises(ValueError):
            TwoFactorLGM()
        with self.assertRaises(ValueError):
            TwoFactorLGM(kappa_ann=0.03)

    def test_init_via_params_dataclass(self) -> None:
        """Verify model initialization from a pre-built TwoFactorLGMParams."""
        params = TwoFactorLGMParams(
            kappa_ann=0.04,
            sigma_grid_yrs=self.sigma_grid,
            sigma_values_ann=self.sigma_values_ann,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs,
        )
        mdl = TwoFactorLGM(params=params)
        self.assertEqual(mdl.model_name, "two_factor_lgm")
        self.assertEqual(mdl.num_factors, 2)
        self.assertEqual(mdl.kappa_ann, 0.04)
        self.assertIs(mdl.two_factor_params, params)

    def test_init_via_keyword_arguments(self) -> None:
        """Verify initialization from individual keyword arguments."""
        mdl = TwoFactorLGM(
            kappa_ann=0.02,
            sigma_grid_yrs=self.sigma_grid,
            sigma_values_ann=self.sigma_values_ann,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs,
        )
        self.assertEqual(mdl.kappa_ann, 0.02)
        self.assertEqual(mdl.num_factors, 2)

    def test_zeta_is_sum_of_factor_variances(self) -> None:
        """Combined accumulated variance equals the sum of factor variances."""
        t = 5.0
        expected = (
            self._expected_two_factor_zeta(t, 0) + self._expected_two_factor_zeta(t, 1)
        )
        self.assertAlmostEqual(self.model.zeta(t), expected, places=12)
        self.assertEqual(self.model.zeta(0.0), 0.0)

    def test_two_factor_reduces_to_single_factor(self) -> None:
        """With factor-2 volatility at zero the two-factor model reduces to LGM."""
        single = LGMModel(
            params=LGMParams(
                kappa_ann=self.kappa,
                sigma_grid_yrs=self.sigma_grid,
                sigma_values_ann=np.array([0.010, 0.012, 0.011, 0.013]),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dfs,
            ),
        )
        two = TwoFactorLGM(
            params=TwoFactorLGMParams(
                kappa_ann=self.kappa,
                sigma_grid_yrs=self.sigma_grid,
                sigma_values_ann=np.array(
                    [[0.010, 0.012, 0.011, 0.013], [0.0, 0.0, 0.0, 0.0]]
                ),
                discount_curve_yrs=self.tenors,
                discount_factors=self.dfs,
            ),
        )
        state = np.array([0.01, -0.02, 0.03])
        self.assertAlmostEqual(two.zeta(5.0), single.zeta(5.0), places=12)
        np.testing.assert_allclose(
            two.zero_coupon_bond(1.0, 5.0, state),
            single.zero_coupon_bond(1.0, 5.0, state),
            rtol=1e-12,
        )
        two_p, two_mkt = two.swaption_price_normal(
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            market_normal_vol_ann=0.008,
            fixed_rate_ann=0.03,
        )
        single_p, single_mkt = single.swaption_price_normal(
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            market_normal_vol_ann=0.008,
            fixed_rate_ann=0.03,
        )
        self.assertAlmostEqual(two_p, single_p, places=12)
        self.assertAlmostEqual(two_mkt, single_mkt, places=12)

    def test_swaption_price_two_factor_uses_summed_variance(self) -> None:
        """Two-factor swaption price equals the single-factor model on summed variance."""
        eff_sigma = np.sqrt(
            self.sigma_values_ann[0] ** 2 + self.sigma_values_ann[1] ** 2
        )
        single = LGMModel(
            params=LGMParams(
                kappa_ann=self.kappa,
                sigma_grid_yrs=self.sigma_grid,
                sigma_values_ann=eff_sigma,
                discount_curve_yrs=self.tenors,
                discount_factors=self.dfs,
            ),
        )
        self.assertAlmostEqual(self.model.zeta(5.0), single.zeta(5.0), places=12)
        single_p, single_mkt = single.swaption_price_normal(
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            market_normal_vol_ann=0.008,
            fixed_rate_ann=0.03,
        )
        two_p, two_mkt = self.model.swaption_price_normal(
            expiry_yrs=2.0,
            swap_tenor_yrs=5.0,
            market_normal_vol_ann=0.008,
            fixed_rate_ann=0.03,
        )
        self.assertGreater(single_p, 0.0)
        self.assertGreater(single_mkt, 0.0)
        self.assertAlmostEqual(two_p, single_p, places=12)
        self.assertAlmostEqual(two_mkt, single_mkt, places=12)

    def test_swaption_price_helper_zero_kappa(self) -> None:
        """Verify the Bachelier swaption helper used by the two-factor model."""
        p, m = _lgm_swaption_price_normal_helper(
            expiry_yrs=1.0,
            swap_tenor_yrs=5.0,
            market_normal_vol_ann=0.008,
            kappa=0.0,
            sigma_grid_yrs=np.array([1.0, 5.0]),
            sigma_values_ann=np.array([0.01, 0.01]),
            curve_yrs=self.tenors,
            curve_dfs=self.dfs,
            fixed_rate_ann=0.03,
        )
        self.assertGreater(p, 0.0)
        self.assertGreater(m, 0.0)

    def test_short_rate_and_zero_coupon_bond(self) -> None:
        """Verify short rate and zero-coupon bond pricing for the combined state."""
        state = np.array([0.01, -0.02, 0.03])
        r = self.model.short_rate(1.0, state)
        self.assertEqual(len(r), 3)
        zcb = self.model.zero_coupon_bond(1.0, 5.0, state)
        self.assertEqual(len(zcb), 3)
        self.assertTrue(np.all(zcb > 0.0))
        self.assertTrue(np.all(zcb < 1.0))

    def test_discount_path_and_simulate_paths(self) -> None:
        """Verify discount factors and simulated state paths shapes."""
        times = np.array([0.0, 0.5, 1.0, 2.0])
        n_paths = 10
        state_paths = np.zeros((n_paths, len(times)))
        disc_paths = self.model.discount_path(times, state_paths)
        self.assertEqual(disc_paths.shape, (n_paths, len(times)))
        np.testing.assert_allclose(disc_paths[:, 0], 1.0)

        paths = self.model.simulate_paths(
            times=times,
            n_paths=n_paths,
            random_type=RandomSequenceType.PSEUDO,
            seed=42,
        )
        self.assertEqual(paths.shape, (n_paths, len(times)))
        np.testing.assert_allclose(paths[:, 0], 0.0)

        dw = np.random.default_rng(123).normal(0.0, 0.5, size=(n_paths, len(times) - 1))
        paths_custom = self.model.simulate_paths(
            times=times,
            n_paths=n_paths,
            dw=dw,
        )
        self.assertEqual(paths_custom.shape, (n_paths, len(times)))


if __name__ == "__main__":
    unittest.main()
