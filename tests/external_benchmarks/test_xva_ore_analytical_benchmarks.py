"""External benchmarks: ORE (Examples 10/13) & Lichters-Stamm-Gallagher XVA checks.

References:
- Open Source Risk Engine (ORE, OpenSourceRisk/Engine) Examples 10 (CVA/DVA/FVA/COLVA
  with CSA) and 13 (Dynamic Initial Margin & MVA).
- Roland Lichters, Roland Stamm, and Donal Gallagher (2015), "Modern Derivatives
  Pricing and Credit Exposure Analysis: Theory and Practice of CSA and XVA Pricing,
  Exposure Simulation and Backtesting", Palgrave Macmillan.
"""

import unittest

import numpy as np
import pytest
from scipy.special import ndtr

from xvasim import (
    CSA,
    CIRHazardRateModel,
    FXForwardTrade,
    GarmanKohlhagenFXModel,
    Portfolio,
    RandomSequenceType,
    compute_colva,
    compute_portfolio_xva,
)


def _black76_fx_forward_ee(
    spot: float,
    strike: float,
    t_eval: float,
    maturity: float,
    vol: float,
    r_dom: float,
    r_for: float,
    notional: float,
) -> tuple[float, float]:
    """Closed-form EE(t) and discounted EE(t) for a long FX Forward under GK."""
    p_d_0_big_t = float(np.exp(-r_dom * maturity))
    p_f_0_big_t = float(np.exp(-r_for * maturity))
    p_d_0_t = float(np.exp(-r_dom * t_eval))
    fwd_0_big_t = spot * p_f_0_big_t / p_d_0_big_t

    sqt = float(np.sqrt(t_eval))
    d1 = (float(np.log(fwd_0_big_t / strike)) + 0.5 * vol * vol * t_eval) / (vol * sqt)
    d2 = d1 - vol * sqt
    disc_ee = notional * p_d_0_big_t * (fwd_0_big_t * float(ndtr(d1)) - strike * float(ndtr(d2)))
    ee = disc_ee / p_d_0_t
    return ee, disc_ee


@pytest.mark.benchmark
class TestXVAOREAnalyticalBenchmarks(unittest.TestCase):
    """Benchmark XvaSim exposure, CVA, COLVA, and CSA/IM against ORE identities."""

    def test_uncollateralized_fx_forward_ee_and_cva_analytical_benchmark(self) -> None:
        """Verify simulated FX forward EE(t) & CVA match closed-form Black-76."""
        spot = 1.15
        r_d = 0.03
        r_f = 0.01
        vol = 0.14
        maturity = 2.0
        n_steps = 16
        notional = 100_000.0
        strike = spot * float(np.exp((r_d - r_f) * maturity))  # Fair ATM forward

        gk = GarmanKohlhagenFXModel(
            spot_fx=spot,
            fx_vol_ann=vol,
            domestic_rate_ann=r_d,
            foreign_rate_ann=r_f,
        )
        fwd = FXForwardTrade(
            trade_id="fx_fwd_atmf",
            notional=notional,
            strike_fx=strike,
            maturity_yrs=maturity,
        )
        portfolio = Portfolio(trades=[fwd])

        tenors = np.linspace(maturity / n_steps, maturity, n_steps)
        cp_spreads = np.full(n_steps, 0.015)
        own_spreads = np.full(n_steps, 0.010)
        lgd = 0.60

        res = compute_portfolio_xva(
            portfolio=portfolio,
            fx_model=gk,
            maturity_yrs=maturity,
            n_steps=n_steps,
            credit_tenors_yrs=tenors,
            counterparty_credit_spreads_ann=cp_spreads,
            own_credit_spreads_ann=own_spreads,
            counterparty_lgd=lgd,
            n_paths=4000,
            random_type=RandomSequenceType.SOBOL,
            seed=42,
        )

        # Analytical Black-76 Expected Exposure curve and exact CVA
        cir_model = CIRHazardRateModel.calibrate_from_spreads(cp_spreads, tenors)
        surv = cir_model.survival_probability(tenors)
        marg_pd = np.diff(np.concatenate(([0.0], 1.0 - surv)))
        analytic_ee = np.empty(n_steps, dtype=np.float64)
        analytic_disc_ee = np.empty(n_steps, dtype=np.float64)
        for idx, t_val in enumerate(tenors):
            ee_t, dee_t = _black76_fx_forward_ee(
                spot=spot,
                strike=strike,
                t_eval=float(t_val),
                maturity=maturity,
                vol=vol,
                r_dom=r_d,
                r_for=r_f,
                notional=notional,
            )
            analytic_ee[idx] = ee_t
            analytic_disc_ee[idx] = dee_t

        analytic_cva = lgd * float(np.sum(analytic_disc_ee * marg_pd))
        sim_ee = res["expected_exposure"]

        np.testing.assert_allclose(sim_ee, analytic_ee, rtol=0.03, atol=25.0)
        self.assertAlmostEqual(
            float(res["cva"]),
            analytic_cva,
            delta=max(0.025 * analytic_cva, 1.0),
        )

    def test_ore_example10_netting_benefit_and_csa_collateralization(self) -> None:
        """Verify ORE Example 10 netting benefit, CSA threshold & COLVA invariants."""
        gk = GarmanKohlhagenFXModel(
            spot_fx=1.20,
            fx_vol_ann=0.15,
            domestic_rate_ann=0.03,
            foreign_rate_ann=0.01,
        )
        maturity = 2.0
        n_steps = 12
        tenors = np.linspace(maturity / n_steps, maturity, n_steps)
        cp_spreads = np.full(n_steps, 0.018)
        own_spreads = np.full(n_steps, 0.012)

        long_fwd = FXForwardTrade(
            trade_id="long_fwd",
            notional=100_000.0,
            strike_fx=1.20,
            maturity_yrs=maturity,
        )
        short_fwd = FXForwardTrade(
            trade_id="short_fwd",
            notional=-60_000.0,
            strike_fx=1.25,
            maturity_yrs=maturity,
        )

        # Standalone vs netted uncollateralized CVA
        cva_long = float(
            compute_portfolio_xva(
                Portfolio(trades=[long_fwd]),
                fx_model=gk,
                maturity_yrs=maturity,
                n_steps=n_steps,
                credit_tenors_yrs=tenors,
                counterparty_credit_spreads_ann=cp_spreads,
                own_credit_spreads_ann=own_spreads,
                n_paths=1500,
                random_type=RandomSequenceType.SOBOL,
                seed=11,
            )["cva"]
        )
        cva_short = float(
            compute_portfolio_xva(
                Portfolio(trades=[short_fwd]),
                fx_model=gk,
                maturity_yrs=maturity,
                n_steps=n_steps,
                credit_tenors_yrs=tenors,
                counterparty_credit_spreads_ann=cp_spreads,
                own_credit_spreads_ann=own_spreads,
                n_paths=1500,
                random_type=RandomSequenceType.SOBOL,
                seed=11,
            )["cva"]
        )
        uncoll_net = compute_portfolio_xva(
            Portfolio(trades=[long_fwd, short_fwd]),
            fx_model=gk,
            maturity_yrs=maturity,
            n_steps=n_steps,
            credit_tenors_yrs=tenors,
            counterparty_credit_spreads_ann=cp_spreads,
            own_credit_spreads_ann=own_spreads,
            n_paths=1500,
            random_type=RandomSequenceType.SOBOL,
            seed=11,
        )
        # Netting strictly reduces CVA vs sum of standalone CVAs
        self.assertLess(float(uncoll_net["cva"]), cva_long + cva_short)

        # Partial threshold CSA lies strictly between zero-threshold and uncollateralized
        partial_csa = CSA(threshold_recv=5_000.0, threshold_post=5_000.0, mta=500.0)
        partial_net = compute_portfolio_xva(
            Portfolio(trades=[long_fwd, short_fwd], csa=partial_csa),
            fx_model=gk,
            maturity_yrs=maturity,
            n_steps=n_steps,
            credit_tenors_yrs=tenors,
            counterparty_credit_spreads_ann=cp_spreads,
            own_credit_spreads_ann=own_spreads,
            funding_spread_borrow_ann=0.006,
            collateral_rate_ann=0.002,
            n_paths=1500,
            random_type=RandomSequenceType.SOBOL,
            seed=11,
        )
        perfect_csa = CSA(threshold_recv=0.0, threshold_post=0.0, mta=0.0)
        perfect_net = compute_portfolio_xva(
            Portfolio(trades=[long_fwd, short_fwd], csa=perfect_csa),
            fx_model=gk,
            maturity_yrs=maturity,
            n_steps=n_steps,
            credit_tenors_yrs=tenors,
            counterparty_credit_spreads_ann=cp_spreads,
            own_credit_spreads_ann=own_spreads,
            funding_spread_borrow_ann=0.006,
            collateral_rate_ann=0.002,
            n_paths=1500,
            random_type=RandomSequenceType.SOBOL,
            seed=11,
        )
        self.assertAlmostEqual(float(perfect_net["cva"]), 0.0, places=10)
        self.assertGreater(float(partial_net["cva"]), float(perfect_net["cva"]))
        self.assertLess(float(partial_net["cva"]), float(uncoll_net["cva"]))
        self.assertAlmostEqual(
            float(partial_net["colva"]),
            float(partial_net["colva_funding"]) + float(partial_net["colva_remuneration"]),
            places=10,
        )

    def test_colva_rehypothecation_and_ore_example13_im_segregation(self) -> None:
        """Verify deterministic COLVA identity and ORE Example 13 IM segregation."""
        # 1. Closed-form deterministic collateral balance COLVA & rehypothecation check
        n_paths = 10
        dt = np.array([0.5, 0.5, 0.5, 0.5])
        times = np.cumsum(dt)
        dfs = np.exp(-0.03 * times)
        coll_bal = np.full((n_paths, 4), -20_000.0)  # Firm posted 20k collateral

        f_spread = 0.008
        r_coll = 0.002
        r_reinv = 0.012
        colva_base = compute_colva(
            collateral_balance=coll_bal,
            time_steps_yrs=dt,
            discount_factor=dfs,
            funding_spread_ann=f_spread,
            collateral_rate_ann=r_coll,
        )
        expected_funding = float(np.sum(f_spread * 20_000.0 * dfs * dt))
        expected_remun = float(np.sum(-r_coll * 20_000.0 * dfs * dt))
        self.assertAlmostEqual(colva_base["colva_funding"], expected_funding, places=8)
        self.assertAlmostEqual(colva_base["colva_remuneration"], expected_remun, places=8)
        self.assertAlmostEqual(colva_base["colva"], expected_funding + expected_remun, places=8)

        colva_rehyp = compute_colva(
            collateral_balance=coll_bal,
            time_steps_yrs=dt,
            discount_factor=dfs,
            funding_spread_ann=f_spread,
            collateral_rate_ann=r_coll,
            collateral_reinvestment_rate_ann=r_reinv,
        )
        expected_rehyp_remun = float(np.sum(-r_reinv * 20_000.0 * dfs * dt))
        self.assertAlmostEqual(colva_rehyp["colva_remuneration"], expected_rehyp_remun, places=8)

        # 2. ORE Example 13: IM segregation removes IM from CSA netting & carries MVA
        gk = GarmanKohlhagenFXModel(
            spot_fx=1.10,
            fx_vol_ann=0.12,
            domestic_rate_ann=0.025,
            foreign_rate_ann=0.015,
        )
        trade = FXForwardTrade(
            trade_id="im_fwd",
            notional=50_000.0,
            strike_fx=1.10,
            maturity_yrs=1.5,
        )
        tenors = np.linspace(0.25, 1.5, 6)
        cp_s = np.full(6, 0.015)
        own_s = np.full(6, 0.010)

        res_unseg = compute_portfolio_xva(
            Portfolio(trades=[trade], csa=CSA(im_segregated=False)),
            fx_model=gk,
            maturity_yrs=1.5,
            n_steps=6,
            credit_tenors_yrs=tenors,
            counterparty_credit_spreads_ann=cp_s,
            own_credit_spreads_ann=own_s,
            im_scaling=0.5,
            im_percentile=95.0,
            n_paths=1000,
            random_type=RandomSequenceType.SOBOL,
            seed=7,
        )
        res_seg = compute_portfolio_xva(
            Portfolio(trades=[trade], csa=CSA(im_segregated=True)),
            fx_model=gk,
            maturity_yrs=1.5,
            n_steps=6,
            credit_tenors_yrs=tenors,
            counterparty_credit_spreads_ann=cp_s,
            own_credit_spreads_ann=own_s,
            im_scaling=0.5,
            im_percentile=95.0,
            n_paths=1000,
            random_type=RandomSequenceType.SOBOL,
            seed=7,
        )
        self.assertGreater(float(res_seg["cva"]), float(res_unseg["cva"]))
        self.assertGreater(float(res_seg["mva"]), 0.0)
