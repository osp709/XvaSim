"""External benchmarks: Reiswich & Wystup FX smile conventions and Malz (1997).

References:
- Dimitri Reiswich and Uwe Wystup (2010), "A Guide to FX Options Quoting
  Conventions", Frankfurt School Working Paper Series No. 137.
- Allan M. Malz (1997), "Option-Implied Probability Distributions and Currency
  Excess Returns", Federal Reserve Bank of New York Staff Reports No. 32.
"""

import unittest

import numpy as np
import pytest
from scipy.special import ndtr

from xvasim import HestonFXModel
from xvasim.models.fx.heston import (
    convert_rr_bf_to_strikes_and_vols,
    malz_delta_smile,
)


def _gk_delta(
    spot: float,
    strike: float,
    maturity_yrs: float,
    vol: float,
    r_dom: float,
    r_for: float,
    option_type: str,
    delta_type: str,
) -> float:
    """Independent Garman-Kohlhagen analytical delta calculator."""
    df_d = float(np.exp(-r_dom * maturity_yrs))
    df_f = float(np.exp(-r_for * maturity_yrs))
    fwd = spot * df_f / df_d
    sqt = float(np.sqrt(maturity_yrs))
    d1 = (float(np.log(fwd / strike)) + 0.5 * vol * vol * maturity_yrs) / (vol * sqt)
    scale = df_f if delta_type == "spot" else 1.0
    if option_type == "call":
        return scale * float(ndtr(d1))
    return -scale * float(ndtr(-d1))


@pytest.mark.benchmark
class TestFXSmileReiswichWystupBenchmarks(unittest.TestCase):
    """Benchmark FX RR/BF strike inversion, Malz smile, and Heston calibration."""

    def test_eurusd_and_usdjpy_25delta_smile_extraction_and_delta_roundtrip(
        self,
    ) -> None:
        """Verify Reiswich & Wystup EURUSD & USDJPY 25d RR/BF wing vols & strikes."""
        scenarios = [
            # (name, spot, r_d, r_f, T, atm, rr25, bf25, delta_type, atm_conv)
            ("EURUSD_fwd_atmf", 1.0850, 0.0500, 0.0350, 0.25, 0.0750, -0.0025, 0.0015, "forward", "atm_forward"),
            ("EURUSD_spot_dns", 1.1000, 0.0450, 0.0265, 0.50, 0.10493, -0.02466, 0.00360, "spot", "dns"),
            ("USDJPY_skewed", 152.00, 0.0025, 0.0480, 0.25, 0.1020, -0.0180, 0.0038, "forward", "dns"),
        ]

        for (
            name,
            spot,
            r_d,
            r_f,
            maturity,
            atm,
            rr25,
            bf25,
            d_type,
            atm_conv,
        ) in scenarios:
            with self.subTest(scenario=name):
                res = convert_rr_bf_to_strikes_and_vols(
                    spot_fx=spot,
                    maturity_yrs=maturity,
                    atm_vol_ann=atm,
                    rr_25_ann=rr25,
                    bf_25_ann=bf25,
                    domestic_rate_ann=r_d,
                    foreign_rate_ann=r_f,
                    delta_type=d_type,
                    atm_convention=atm_conv,
                )
                strikes = res["strikes"]
                vols = res["vols"]
                opt_types = res["option_types"]

                expected_p25 = atm + bf25 - 0.5 * rr25
                expected_c25 = atm + bf25 + 0.5 * rr25
                self.assertAlmostEqual(float(vols[0]), expected_p25, places=12)
                self.assertAlmostEqual(float(vols[1]), atm, places=12)
                self.assertAlmostEqual(float(vols[2]), expected_c25, places=12)
                self.assertTrue(strikes[0] < strikes[1] < strikes[2])

                # Each inverted strike must reproduce exact 25-delta under GK
                p25_delta = _gk_delta(
                    spot, float(strikes[0]), maturity, float(vols[0]), r_d, r_f, "put", d_type
                )
                c25_delta = _gk_delta(
                    spot, float(strikes[2]), maturity, float(vols[2]), r_d, r_f, "call", d_type
                )
                self.assertAlmostEqual(p25_delta, -0.25, places=8)
                self.assertAlmostEqual(c25_delta, 0.25, places=8)
                self.assertEqual(opt_types, ["put", "call", "call"])

                if atm_conv == "dns":
                    # DNS call + put delta sum to zero
                    atm_call_d = _gk_delta(
                        spot, float(strikes[1]), maturity, float(vols[1]), r_d, r_f, "call", "forward"
                    )
                    atm_put_d = _gk_delta(
                        spot, float(strikes[1]), maturity, float(vols[1]), r_d, r_f, "put", "forward"
                    )
                    self.assertAlmostEqual(atm_call_d + atm_put_d, 0.0, places=8)

    def test_malz_1997_delta_smile_exact_pillar_reproduction(self) -> None:
        """Verify Malz (1997) polynomial matches 10d, 25d, and 50d market quotes."""
        atm = 0.105
        rr25 = -0.024
        bf25 = 0.0035
        rr10 = -0.042
        bf10 = 0.0095

        # 3-pillar (quadratic) Malz formula
        v_25p = float(malz_delta_smile(0.75, atm, rr25, bf25))
        v_atm = float(malz_delta_smile(0.50, atm, rr25, bf25))
        v_25c = float(malz_delta_smile(0.25, atm, rr25, bf25))
        self.assertAlmostEqual(v_atm, atm, places=12)
        self.assertAlmostEqual(v_25c - v_25p, rr25, places=12)
        self.assertAlmostEqual(0.5 * (v_25c + v_25p) - v_atm, bf25, places=12)

        # 5-pillar (quartic) Malz formula
        deltas = np.array([0.90, 0.75, 0.50, 0.25, 0.10])
        vols = malz_delta_smile(deltas, atm, rr25, bf25, rr_10_ann=rr10, bf_10_ann=bf10)
        assert isinstance(vols, np.ndarray)
        self.assertAlmostEqual(float(vols[2]), atm, places=12)
        self.assertAlmostEqual(float(vols[3] - vols[1]), rr25, places=12)
        self.assertAlmostEqual(0.5 * float(vols[3] + vols[1]) - float(vols[2]), bf25, places=12)
        self.assertAlmostEqual(float(vols[4] - vols[0]), rr10, places=12)
        self.assertAlmostEqual(0.5 * float(vols[4] + vols[0]) - float(vols[2]), bf10, places=12)

    def test_heston_calibration_to_reiswich_wystup_usdjpy_smile(self) -> None:
        """Verify HestonFXModel.calibrate_to_rr_bf fits multi-pillar FX skew."""
        spot = 152.0
        r_d = 0.0025
        r_f = 0.0480
        tenors = np.array([0.25, 1.0])
        atm_vols = np.array([0.102, 0.108])
        rr_25 = np.array([-0.018, -0.022])
        bf_25 = np.array([0.0038, 0.0045])
        rr_10 = np.array([-0.032, -0.039])
        bf_10 = np.array([0.0105, 0.0125])

        heston = HestonFXModel.calibrate_to_rr_bf(
            spot_fx=spot,
            maturity_yrs=tenors,
            atm_vol_ann=atm_vols,
            rr_25_ann=rr_25,
            bf_25_ann=bf_25,
            rr_10_ann=rr_10,
            bf_10_ann=bf_10,
            domestic_rate_ann=r_d,
            foreign_rate_ann=r_f,
            delta_type="forward",
            atm_convention="dns",
        )
        # Pronounced negative RR implies negative spot-vol correlation
        self.assertLess(heston.rho, 0.0)

        for idx, tau in enumerate(tenors):
            quotes = convert_rr_bf_to_strikes_and_vols(
                spot_fx=spot,
                maturity_yrs=float(tau),
                atm_vol_ann=float(atm_vols[idx]),
                rr_25_ann=float(rr_25[idx]),
                bf_25_ann=float(bf_25[idx]),
                rr_10_ann=float(rr_10[idx]),
                bf_10_ann=float(bf_10[idx]),
                domestic_rate_ann=r_d,
                foreign_rate_ann=r_f,
                delta_type="forward",
                atm_convention="dns",
            )
            for k_val, mkt_p, opt_t in zip(
                quotes["strikes"],
                quotes["market_prices"],
                quotes["option_types"],
                strict=True,
            ):
                model_p = heston.closed_form_option_price(
                    strike=float(k_val),
                    maturity_yrs=float(tau),
                    option_type=opt_t,
                )
                self.assertLess(abs(model_p - float(mkt_p)) / spot, 1.5e-3)
