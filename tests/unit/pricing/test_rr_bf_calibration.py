"""Tests for Risk Reversal (RR) and Butterfly (BF) FX option calibration."""

from __future__ import annotations

import unittest

import numpy as np

from xvasim.models.base import FXModel
from xvasim.models.fx.garman_kohlhagen import GarmanKohlhagenFXParams
from xvasim.models.fx.heston import (
    HestonFXModel,
    HestonFXParams,
    convert_rr_bf_to_strikes_and_vols,
    malz_delta_smile,
)
from xvasim.pricing_engine import calibrate_fx_model_to_rr_bf


class TestRRBFCalibration(unittest.TestCase):
    """Unit tests for RR/BF conversion, Malz smile, and model calibration."""

    def setUp(self) -> None:
        self.spot_fx = 1.10
        self.maturity_yrs = 1.0
        self.atm_vol_ann = 0.10
        self.rr_25_ann = -0.015
        self.bf_25_ann = 0.003
        self.rr_10_ann = -0.025
        self.bf_10_ann = 0.008
        self.dom_rate_ann = 0.02
        self.for_rate_ann = 0.01

    def test_convert_rr_bf_to_strikes_and_vols_3_pillars(self) -> None:
        """Verify 3-pillar strike and vol conversion (ATM and 25-delta)."""
        data = convert_rr_bf_to_strikes_and_vols(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            domestic_rate_ann=self.dom_rate_ann,
            foreign_rate_ann=self.for_rate_ann,
        )

        strikes = data["strikes"]
        vols = data["vols"]
        deltas = data["deltas"]
        opt_types = data["option_types"]
        mkt_prices = data["market_prices"]
        forward = data["forward"]

        self.assertEqual(len(strikes), 3)
        self.assertEqual(len(vols), 3)
        self.assertEqual(len(deltas), 3)
        self.assertEqual(len(opt_types), 3)

        # Strikes must be strictly increasing: K_25P < K_ATM < K_25C
        self.assertLess(strikes[0], strikes[1])
        self.assertLess(strikes[1], strikes[2])

        # Forward must match S0 * exp((dom - for) * T)
        expected_forward = self.spot_fx * np.exp(
            (self.dom_rate_ann - self.for_rate_ann) * self.maturity_yrs
        )
        self.assertAlmostEqual(forward, expected_forward, places=6)

        # ATM forward strike
        self.assertAlmostEqual(strikes[1], forward, places=6)

        # Check vols: 25P, ATM, 25C
        expected_p25_vol = self.atm_vol_ann + self.bf_25_ann - 0.5 * self.rr_25_ann
        expected_c25_vol = self.atm_vol_ann + self.bf_25_ann + 0.5 * self.rr_25_ann
        self.assertAlmostEqual(vols[0], expected_p25_vol, places=8)
        self.assertAlmostEqual(vols[1], self.atm_vol_ann, places=8)
        self.assertAlmostEqual(vols[2], expected_c25_vol, places=8)

        # Option types and deltas
        self.assertEqual(opt_types, ["put", "call", "call"])
        np.testing.assert_allclose(deltas, [-0.25, 0.50, 0.25])

        # All market prices must be strictly positive
        for price in mkt_prices:
            self.assertGreater(price, 0.0)

    def test_convert_rr_bf_to_strikes_and_vols_5_pillars(self) -> None:
        """Verify 5-pillar strike and vol conversion (10-delta, 25-delta, ATM)."""
        data = convert_rr_bf_to_strikes_and_vols(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            rr_10_ann=self.rr_10_ann,
            bf_10_ann=self.bf_10_ann,
            domestic_rate_ann=self.dom_rate_ann,
            foreign_rate_ann=self.for_rate_ann,
        )

        strikes = data["strikes"]
        vols = data["vols"]
        deltas = data["deltas"]
        opt_types = data["option_types"]

        self.assertEqual(len(strikes), 5)
        # Strictly increasing: K_10P < K_25P < K_ATM < K_25C < K_10C
        for i in range(4):
            self.assertLess(strikes[i], strikes[i + 1])

        # 10P and 10C vols
        expected_p10_vol = self.atm_vol_ann + self.bf_10_ann - 0.5 * self.rr_10_ann
        expected_c10_vol = self.atm_vol_ann + self.bf_10_ann + 0.5 * self.rr_10_ann
        self.assertAlmostEqual(vols[0], expected_p10_vol, places=8)
        self.assertAlmostEqual(vols[4], expected_c10_vol, places=8)

        self.assertEqual(opt_types, ["put", "put", "call", "call", "call"])
        np.testing.assert_allclose(deltas, [-0.10, -0.25, 0.50, 0.25, 0.10])

    def test_convert_conventions_and_discount_curves(self) -> None:
        """Verify spot delta, DNS convention, and discount curve interpolation."""
        # Spot delta
        data_spot = convert_rr_bf_to_strikes_and_vols(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            delta_type="spot",
            atm_convention="dns",
        )
        self.assertEqual(len(data_spot["strikes"]), 3)
        # DNS ATM strike differs from forward: K_atm = F * exp(0.5 * vol^2 * T)
        forward = data_spot["forward"]
        expected_k_dns = forward * np.exp(0.5 * (self.atm_vol_ann**2) * self.maturity_yrs)
        self.assertAlmostEqual(data_spot["strikes"][1], expected_k_dns, places=6)

        # Discount curve interpolation
        dom_curve_yrs = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
        dom_dfs = np.exp(-0.025 * dom_curve_yrs)
        for_curve_yrs = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
        for_dfs = np.exp(-0.015 * for_curve_yrs)

        data_curves = convert_rr_bf_to_strikes_and_vols(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            discount_curve_domestic_yrs=dom_curve_yrs,
            discount_factors_domestic=dom_dfs,
            discount_curve_foreign_yrs=for_curve_yrs,
            discount_factors_foreign=for_dfs,
        )
        self.assertAlmostEqual(
            data_curves["df_domestic"], np.exp(-0.025 * 1.0), places=6
        )
        self.assertAlmostEqual(
            data_curves["df_foreign"], np.exp(-0.015 * 1.0), places=6
        )

    def test_convert_validation_errors(self) -> None:
        """Verify input validation and error raising in conversion helper."""
        # Non-positive spot
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=-1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
            )
        # Non-positive maturity
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=0.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
            )
        # Non-positive atm vol
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.0,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
            )
        # Invalid delta_type
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
                delta_type="invalid",
            )
        # Invalid atm_convention
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
                atm_convention="unknown",
            )
        # Only one of rr_10 or bf_10 provided
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
                rr_10_ann=-0.02,
                bf_10_ann=None,
            )
        # Non-positive resulting vols
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.05,
                rr_25_ann=0.20,
                bf_25_ann=-0.04,
            )
        # 10-delta non-positive resulting vols
        with self.assertRaises(ValueError):
            convert_rr_bf_to_strikes_and_vols(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.05,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
                rr_10_ann=0.20,
                bf_10_ann=-0.04,
            )

    def test_malz_delta_smile_3_point(self) -> None:
        """Verify Malz continuous smile interpolation for 3-point calibration."""
        atm = self.atm_vol_ann
        rr = self.rr_25_ann
        bf = self.bf_25_ann

        # ATM at delta = 0.50
        vol_atm = malz_delta_smile(0.50, atm, rr, bf)
        self.assertAlmostEqual(float(vol_atm), atm, places=8)

        # 25-delta call at delta = 0.25 (x = -0.25): vol = atm + bf + 0.5 * rr
        vol_c25 = malz_delta_smile(0.25, atm, rr, bf)
        expected_c25 = atm + bf + 0.5 * rr
        self.assertAlmostEqual(float(vol_c25), expected_c25, places=8)

        # 25-delta put at delta = 0.75 (x = 0.25): vol = atm + bf - 0.5 * rr
        vol_p25 = malz_delta_smile(0.75, atm, rr, bf)
        expected_p25 = atm + bf - 0.5 * rr
        self.assertAlmostEqual(float(vol_p25), expected_p25, places=8)

        # Array evaluation
        deltas = np.array([0.25, 0.50, 0.75])
        vols_arr = malz_delta_smile(deltas, atm, rr, bf)
        self.assertIsInstance(vols_arr, np.ndarray)
        np.testing.assert_allclose(vols_arr, [expected_c25, atm, expected_p25])

    def test_malz_delta_smile_5_point(self) -> None:
        """Verify Malz continuous smile interpolation for 5-point calibration."""
        atm = self.atm_vol_ann
        rr25 = self.rr_25_ann
        bf25 = self.bf_25_ann
        rr10 = self.rr_10_ann
        bf10 = self.bf_10_ann

        # Exact reproduction at all 5 pillars
        deltas = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
        vols = malz_delta_smile(deltas, atm, rr25, bf25, rr10, bf10)

        exp_c10 = atm + bf10 + 0.5 * rr10
        exp_c25 = atm + bf25 + 0.5 * rr25
        exp_atm = atm
        exp_p25 = atm + bf25 - 0.5 * rr25
        exp_p10 = atm + bf10 - 0.5 * rr10

        np.testing.assert_allclose(
            vols,
            [exp_c10, exp_c25, exp_atm, exp_p25, exp_p10],
            rtol=1e-7,
            atol=1e-7,
        )

    def test_malz_validation_errors(self) -> None:
        """Verify error checking in malz_delta_smile."""
        with self.assertRaises(ValueError):
            malz_delta_smile(0.0, 0.1, 0.0, 0.0)
        with self.assertRaises(ValueError):
            malz_delta_smile(1.0, 0.1, 0.0, 0.0)
        with self.assertRaises(ValueError):
            malz_delta_smile(np.array([-0.1, 0.5]), 0.1, 0.0, 0.0)
        with self.assertRaises(ValueError):
            malz_delta_smile(0.5, -0.1, 0.0, 0.0)

    def test_heston_calibrate_to_rr_bf_single_tenor(self) -> None:
        """Verify single-tenor Heston calibration to 25-delta quotes."""
        model = HestonFXModel.calibrate_to_rr_bf(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            domestic_rate_ann=self.dom_rate_ann,
            foreign_rate_ann=self.for_rate_ann,
            fixed_kappa=2.5,
            max_iter=50,
        )

        self.assertIsInstance(model, HestonFXModel)
        params = model.params
        self.assertGreater(params.v_0, 0.0)
        self.assertGreater(params.theta_ann, 0.0)
        self.assertGreater(params.sigma_v_ann, 0.0)
        self.assertLess(abs(params.rho), 1.0)
        self.assertEqual(params.kappa_ann, 2.5)

        # Negative RR implies negative correlation rho (downward sloping smile)
        self.assertLess(params.rho, 0.0)

        # Check model prices vs market prices
        data = convert_rr_bf_to_strikes_and_vols(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            domestic_rate_ann=self.dom_rate_ann,
            foreign_rate_ann=self.for_rate_ann,
        )
        for k_val, opt_type, p_mkt in zip(
            data["strikes"],
            data["option_types"],
            data["market_prices"],
            strict=True,
        ):
            p_model = model.closed_form_option_price(
                k_val, self.maturity_yrs, opt_type
            )
            # Market prices are well approximated (within 25 bps of spot)
            self.assertAlmostEqual(p_model, p_mkt, delta=0.005)

    def test_heston_calibrate_to_rr_bf_multi_tenor_and_5_pillars(self) -> None:
        """Verify multi-tenor 5-pillar Heston calibration with free kappa."""
        maturities = [0.5, 1.0]
        atm_vols = [0.10, 0.11]
        rr25 = [-0.015, -0.018]
        bf25 = [0.003, 0.0035]
        rr10 = [-0.025, -0.028]
        bf10 = [0.008, 0.009]

        model = HestonFXModel.calibrate_to_rr_bf(
            spot_fx=self.spot_fx,
            maturity_yrs=maturities,
            atm_vol_ann=atm_vols,
            rr_25_ann=rr25,
            bf_25_ann=bf25,
            rr_10_ann=rr10,
            bf_10_ann=bf10,
            domestic_rate_ann=self.dom_rate_ann,
            foreign_rate_ann=self.for_rate_ann,
            max_iter=60,
        )

        self.assertIsInstance(model, HestonFXModel)
        params = model.params
        self.assertGreater(params.v_0, 0.0)
        self.assertGreater(params.kappa_ann, 0.0)
        self.assertGreater(params.theta_ann, 0.0)
        self.assertGreater(params.sigma_v_ann, 0.0)
        self.assertLess(abs(params.rho), 1.0)

    def test_heston_calibrate_with_initial_params(self) -> None:
        """Verify calibration using custom initial_params."""
        init_p = HestonFXParams(
            spot_fx=self.spot_fx,
            v_0=0.01,
            kappa_ann=2.0,
            theta_ann=0.01,
            sigma_v_ann=0.2,
            rho=-0.3,
        )
        # With fixed_kappa
        m1 = HestonFXModel.calibrate_to_rr_bf(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            fixed_kappa=2.5,
            initial_params=init_p,
            max_iter=30,
        )
        self.assertEqual(m1.params.kappa_ann, 2.5)

        # Free kappa
        m2 = HestonFXModel.calibrate_to_rr_bf(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            initial_params=init_p,
            max_iter=30,
        )
        self.assertGreater(m2.params.kappa_ann, 0.0)

    def test_heston_calibration_validation_errors(self) -> None:
        """Verify error checking in Heston calibration."""
        # Non-positive spot
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=-1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
            )
        # Length mismatch
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=1.0,
                maturity_yrs=[1.0, 2.0],
                atm_vol_ann=[0.1],
                rr_25_ann=[0.0, 0.0],
                bf_25_ann=[0.0, 0.0],
            )
        # Non-positive maturity
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=1.0,
                maturity_yrs=-1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
            )
        # Non-positive atm vol
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=-0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
            )
        # Incomplete 10-delta
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=1.0,
                maturity_yrs=1.0,
                atm_vol_ann=0.1,
                rr_25_ann=0.0,
                bf_25_ann=0.0,
                rr_10_ann=-0.02,
                bf_10_ann=None,
            )
        # 10-delta length mismatch
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=1.0,
                maturity_yrs=[1.0, 2.0],
                atm_vol_ann=[0.1, 0.1],
                rr_25_ann=[0.0, 0.0],
                bf_25_ann=[0.0, 0.0],
                rr_10_ann=[-0.02],
                bf_10_ann=[-0.02, -0.02],
            )
        with self.assertRaises(ValueError):
            HestonFXModel.calibrate_to_rr_bf(
                spot_fx=1.0,
                maturity_yrs=[1.0, 2.0],
                atm_vol_ann=[0.1, 0.1],
                rr_25_ann=[0.0, 0.0],
                bf_25_ann=[0.0, 0.0],
                rr_10_ann=[-0.02, -0.02],
                bf_10_ann=[-0.02],
            )

    def test_generic_calibrate_fx_model_to_rr_bf(self) -> None:
        """Verify generic dispatcher calibrate_fx_model_to_rr_bf."""
        # Heston dispatch
        h_params = calibrate_fx_model_to_rr_bf(
            spot_fx=self.spot_fx,
            maturity_yrs=self.maturity_yrs,
            atm_vol_ann=self.atm_vol_ann,
            rr_25_ann=self.rr_25_ann,
            bf_25_ann=self.bf_25_ann,
            fixed_kappa=3.0,
            model_type="heston",
            max_iter=30,
        )
        self.assertIsInstance(h_params, HestonFXParams)
        self.assertEqual(h_params.kappa_ann, 3.0)

        # Garman-Kohlhagen dispatch
        gk_params = calibrate_fx_model_to_rr_bf(
            spot_fx=self.spot_fx,
            maturity_yrs=[0.5, 1.0],
            atm_vol_ann=[0.10, 0.12],
            rr_25_ann=[-0.01, -0.01],
            bf_25_ann=[0.002, 0.002],
            model_type="garman_kohlhagen",
        )
        self.assertIsInstance(gk_params, GarmanKohlhagenFXParams)
        self.assertAlmostEqual(gk_params.fx_vol_ann, 0.11, places=6)

        # Unsupported model_type
        with self.assertRaises(ValueError):
            calibrate_fx_model_to_rr_bf(
                spot_fx=self.spot_fx,
                maturity_yrs=self.maturity_yrs,
                atm_vol_ann=self.atm_vol_ann,
                rr_25_ann=self.rr_25_ann,
                bf_25_ann=self.bf_25_ann,
                model_type="unsupported_model",
            )

    def test_base_fx_model_not_implemented(self) -> None:
        """Verify base FXModel.calibrate_to_rr_bf raises NotImplementedError."""
        with self.assertRaises(NotImplementedError):
            FXModel.calibrate_to_rr_bf()


if __name__ == "__main__":
    unittest.main()
