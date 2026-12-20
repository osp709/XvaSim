"""Tests for the Two-Currency modular FX model."""

import unittest

import numpy as np

from xvasim.models.fx.two_currency import (
    TwoCurrencyFXModel,
    TwoCurrencyFXParams,
)
from xvasim.models.ir.cir import CIRInterestRateModel
from xvasim.models.ir.hull_white import HullWhite1FModel
from xvasim.models.ir.lgm import LGMModel, LGMParams
from xvasim.models.ir.two_factor_lgm import TwoFactorLGM
from xvasim.models.ir.vasicek import VasicekModel
from xvasim.qmc import RandomSequenceType


class TestTwoCurrencyFXModel(unittest.TestCase):
    """Unit tests for TwoCurrencyFXModel initialization, validation, and multi-asset simulation."""

    def setUp(self) -> None:
        self.tenors = np.array([0.0, 1.0, 5.0, 10.0])
        self.dfs_dom = np.exp(-0.03 * self.tenors)
        self.dfs_for = np.exp(-0.02 * self.tenors)

        self.dom_model = HullWhite1FModel(
            a_ann=0.03,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        self.for_model = HullWhite1FModel(
            a_ann=0.04,
            sigma_ann=0.015,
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

        self.model = TwoCurrencyFXModel(
            domestic_ir_model=self.dom_model,
            foreign_ir_model=self.for_model,
            spot_fx=1.15,
            fx_vol_ann=0.12,
            correlation_matrix=self.corr,
        )

    def test_properties(self) -> None:
        """Verify model properties and getters."""
        self.assertEqual(self.model.model_name, "two_currency")
        self.assertEqual(self.model.spot_fx, 1.15)
        self.assertEqual(self.model.fx_vol_ann, 0.12)
        self.assertIs(self.model.domestic_ir_model, self.dom_model)
        self.assertIs(self.model.foreign_ir_model, self.for_model)
        np.testing.assert_array_equal(self.model.correlation_matrix, self.corr)

    def test_invalid_correlation_matrix_raises(self) -> None:
        """Invalid correlation matrix shape raises ValueError."""
        with self.assertRaises(ValueError):
            TwoCurrencyFXModel(
                domestic_ir_model=self.dom_model,
                foreign_ir_model=self.for_model,
                spot_fx=1.15,
                fx_vol_ann=0.12,
                correlation_matrix=np.eye(2),
            )

    def test_from_ir_models(self) -> None:
        """Verify factory constructor from_ir_models with LGMParams and model instances."""
        dom_p = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.01]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        for_p = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.012]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        # from_ir_models with LGMParams converts to LGMModel
        mdl = TwoCurrencyFXModel.from_ir_models(
            domestic=dom_p,
            foreign=for_p,
            spot_fx=1.20,
            fx_vol_ann=0.10,
            correlation_matrix=self.corr,
        )
        self.assertIsInstance(mdl.domestic_ir_model, LGMModel)
        self.assertIsInstance(mdl.foreign_ir_model, LGMModel)

        # from_ir_models with InterestRateModel instances passes through
        mdl_ir = TwoCurrencyFXModel.from_ir_models(
            domestic=self.dom_model,
            foreign=self.for_model,
            spot_fx=1.20,
            fx_vol_ann=0.10,
            correlation_matrix=self.corr,
        )
        self.assertIs(mdl_ir.domestic_ir_model, self.dom_model)
        self.assertIs(mdl_ir.foreign_ir_model, self.for_model)

    def test_from_params(self) -> None:
        """Verify construction via TwoCurrencyFXParams and from_params."""
        params = TwoCurrencyFXParams(
            domestic_ir_model=self.dom_model,
            foreign_ir_model=self.for_model,
            spot_fx=1.20,
            fx_vol_ann=0.10,
            correlation_matrix=self.corr,
        )
        mdl = TwoCurrencyFXModel.from_params(params)
        self.assertEqual(mdl.model_name, "two_currency")
        self.assertEqual(mdl.spot_fx, 1.20)
        self.assertEqual(mdl.fx_vol_ann, 0.10)
        self.assertIs(mdl.domestic_ir_model, self.dom_model)
        self.assertIs(mdl.foreign_ir_model, self.for_model)
        np.testing.assert_array_equal(mdl.correlation_matrix, self.corr)

        params_rt = mdl.params
        self.assertIsInstance(params_rt, TwoCurrencyFXParams)
        self.assertIs(params_rt.domestic_ir_model, self.dom_model)
        self.assertIs(params_rt.foreign_ir_model, self.for_model)
        self.assertEqual(params_rt.spot_fx, 1.20)
        self.assertEqual(params_rt.fx_vol_ann, 0.10)
        np.testing.assert_array_equal(params_rt.correlation_matrix, self.corr)

    def test_from_params_converts_lgm_params(self) -> None:
        """LGMParams components are converted to LGMModel instances."""
        dom_p = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.01]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        for_p = LGMParams(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.012]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        params = TwoCurrencyFXParams(
            domestic_ir_model=dom_p,
            foreign_ir_model=for_p,
            spot_fx=1.20,
            fx_vol_ann=0.10,
            correlation_matrix=self.corr,
        )
        mdl = TwoCurrencyFXModel.from_params(params)
        self.assertIsInstance(mdl.domestic_ir_model, LGMModel)
        self.assertIsInstance(mdl.foreign_ir_model, LGMModel)

    def test_from_params_invalid_correlation_raises(self) -> None:
        """Invalid correlation matrix shape via params raises ValueError."""
        params = TwoCurrencyFXParams(
            domestic_ir_model=self.dom_model,
            foreign_ir_model=self.for_model,
            spot_fx=1.20,
            fx_vol_ann=0.10,
            correlation_matrix=np.eye(2),
        )
        with self.assertRaises(ValueError):
            TwoCurrencyFXModel.from_params(params)

    def test_simulate_paths_hw(self) -> None:
        """Verify path simulation with Hull-White interest rate models."""
        times, x_dom, x_for, fx_spot = self.model.simulate_paths(
            maturity_yrs=2.0,
            n_paths=50,
            n_steps=4,
            random_type=RandomSequenceType.PSEUDO,
            seed=42,
        )
        self.assertEqual(len(times), 5)
        self.assertEqual(x_dom.shape, (50, 5))
        self.assertEqual(x_for.shape, (50, 5))
        self.assertEqual(fx_spot.shape, (50, 5))
        np.testing.assert_allclose(fx_spot[:, 0], 1.15)
        self.assertTrue(np.all(fx_spot > 0.0))

    def test_simulate_paths_lgm(self) -> None:
        """Verify path simulation with LGM interest rate models."""
        dom_lgm = LGMModel(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.01]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        for_lgm = LGMModel(
            kappa_ann=0.04,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([0.012]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        lgm_fx = TwoCurrencyFXModel(
            domestic_ir_model=dom_lgm,
            foreign_ir_model=for_lgm,
            spot_fx=1.10,
            fx_vol_ann=0.14,
            correlation_matrix=self.corr,
        )
        _times, _x_dom, _x_for, fx_spot = lgm_fx.simulate_paths(
            maturity_yrs=1.0,
            n_paths=30,
            n_steps=4,
            seed=123,
        )
        self.assertEqual(fx_spot.shape, (30, 5))
        np.testing.assert_allclose(fx_spot[:, 0], 1.10)

    def test_hw_state_continuity_and_quanto_drift(self) -> None:
        """HW1F state evolves continuously across steps and applies quanto drift."""
        t_mat = 2.0
        n_steps = 40
        n_paths = 4000
        dt = t_mat / n_steps
        a = self.dom_model.a_ann
        sig = self.dom_model.sigma_ann

        # Zero-correlation baseline vs positive correlation for foreign quanto shift
        mdl_zero = TwoCurrencyFXModel(
            domestic_ir_model=self.dom_model,
            foreign_ir_model=self.for_model,
            spot_fx=1.15,
            fx_vol_ann=0.20,
            correlation_matrix=np.eye(3),
        )
        corr_pos = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.8], [0.0, 0.8, 1.0]],
            dtype=np.float64,
        )
        mdl_pos = TwoCurrencyFXModel(
            domestic_ir_model=self.dom_model,
            foreign_ir_model=self.for_model,
            spot_fx=1.15,
            fx_vol_ann=0.20,
            correlation_matrix=corr_pos,
        )
        _, x_dom, x_for_0, _ = mdl_zero.simulate_paths(
            t_mat, n_paths, n_steps, random_type=RandomSequenceType.SOBOL, seed=7
        )
        _, _, x_for_pos, _ = mdl_pos.simulate_paths(
            t_mat, n_paths, n_steps, random_type=RandomSequenceType.SOBOL, seed=7
        )

        # Domestic OU state variance must accumulate over T=2Y, not reset every step
        # Discrete OU sum with exp(-a*dt): sig^2 * dt * (1 - exp(-2*a*T))/(1 - exp(-2*a*dt))
        expected_var = (
            (sig**2)
            * dt
            * (1.0 - np.exp(-2.0 * a * t_mat))
            / (1.0 - np.exp(-2.0 * a * dt))
        )
        emp_var = float(np.var(x_dom[:, -1]))
        self.assertAlmostEqual(emp_var, expected_var, delta=0.15 * expected_var)

        # Positive rho_{f, fx} induces negative quanto drift on x_for
        self.assertLess(float(np.mean(x_for_pos[:, -1])), float(np.mean(x_for_0[:, -1])))

    def test_simulate_paths_vasicek_cir_and_two_factor_lgm(self) -> None:
        """Verify TwoCurrencyFXModel supports Vasicek, CIR, and TwoFactorLGM legs."""
        vas = VasicekModel(
            kappa_ann=0.2,
            theta_ann=0.04,
            sigma_ann=0.015,
            r0_ann=0.035,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        cir = CIRInterestRateModel(
            kappa_ann=0.3,
            theta_ann=0.025,
            sigma_ann=0.05,
            r0_ann=0.02,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_for,
        )
        corr_pos = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.7], [0.0, 0.7, 1.0]],
            dtype=np.float64,
        )
        fx_vc = TwoCurrencyFXModel(
            domestic_ir_model=vas,
            foreign_ir_model=cir,
            spot_fx=1.10,
            fx_vol_ann=0.18,
            correlation_matrix=corr_pos,
        )
        fx_vc_zero = TwoCurrencyFXModel(
            domestic_ir_model=vas,
            foreign_ir_model=cir,
            spot_fx=1.10,
            fx_vol_ann=0.18,
            correlation_matrix=np.eye(3),
        )
        _, x_d, x_f_pos, spot_vc = fx_vc.simulate_paths(
            1.5, 256, 12, random_type=RandomSequenceType.SOBOL, seed=11
        )
        _, _, x_f_0, _ = fx_vc_zero.simulate_paths(
            1.5, 256, 12, random_type=RandomSequenceType.SOBOL, seed=11
        )
        # Initial states must equal r0_ann (not 0.0)
        np.testing.assert_allclose(x_d[:, 0], 0.035)
        np.testing.assert_allclose(x_f_pos[:, 0], 0.02)
        self.assertTrue(np.all(x_f_pos >= 0.0))
        self.assertTrue(np.all(spot_vc > 0.0))
        # Quanto drift shifts foreign CIR rate downward when rho_{f, fx} > 0
        self.assertLess(float(np.mean(x_f_pos[:, -1])), float(np.mean(x_f_0[:, -1])))

        # TwoFactorLGM legs
        tf_dom = TwoFactorLGM(
            kappa_ann=0.03,
            sigma_grid_yrs=np.array([5.0]),
            sigma_values_ann=np.array([[0.008], [0.006]]),
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        fx_tf = TwoCurrencyFXModel(
            domestic_ir_model=tf_dom,
            foreign_ir_model=vas,
            spot_fx=1.20,
            fx_vol_ann=0.12,
            correlation_matrix=np.eye(3),
        )
        _, x_tf, x_v_for, spot_tf = fx_tf.simulate_paths(1.0, 64, 4, seed=5)
        np.testing.assert_allclose(x_tf[:, 0], 0.0)
        np.testing.assert_allclose(x_v_for[:, 0], 0.035)
        self.assertTrue(np.all(spot_tf > 0.0))

        # Zero mean-reversion HW1F branch in step_state
        hw_zero_a = HullWhite1FModel(
            a_ann=0.0,
            sigma_ann=0.01,
            discount_curve_yrs=self.tenors,
            discount_factors=self.dfs_dom,
        )
        s_next = hw_zero_a.step_state(
            0.0, 0.25, np.zeros(4), np.zeros(4), quanto_corr_vol=0.1
        )
        np.testing.assert_allclose(s_next, -0.01 * 0.1 * 0.25)


if __name__ == "__main__":
    unittest.main()
