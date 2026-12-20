# External Literature & Open-Source Reference Benchmarks

This suite validates `XvaSim` models, pricers, calibration routines, and XVA analytics against published quantitative finance benchmarks and open-source reference designs (QuantLib and Open Source Risk Engine / ORE).

## Benchmark Modules

| File | External Reference | What Is Validated |
| :--- | :--- | :--- |
| [`test_heston_andersen_2008.py`](test_heston_andersen_2008.py) | Andersen (2008) Cases I–III; Lewis (2001); Albrecher et al. (2007) | Exact `closed_form_option_price` & `conditional_option_price` across $K \in \{70, 100, 140\}$ under Feller violation, independent `scipy.integrate.quad` Lewis/Albrecher verification with domestic/foreign carry, Put-Call parity, and Full-Truncation Euler step-size convergence ($\Delta t = 0.5 \to 0.05$) on Case I inside `Portfolio`. |
| [`test_fx_smile_reiswich_wystup.py`](test_fx_smile_reiswich_wystup.py) | Reiswich & Wystup (2010); Malz (1997) | EURUSD & USDJPY 25-delta RR/BF strike & wing-vol extraction (`forward` / `spot` delta, `atm_forward` / `dns`) verified against Black-76 delta equations, 3- & 5-pillar Malz continuous delta-smile reproduction, and `HestonFXModel.calibrate_to_rr_bf` multi-pillar skew fitting. |
| [`test_bermudan_and_lgm_benchmarks.py`](test_bermudan_and_lgm_benchmarks.py) | Brigo & Mercurio (2006) Ch. 4; QuantLib (`BermudanSwaption.cpp`); Andersen & Piterbarg (2010) | Single-exercise Bermudan vs. European LGM exact match across moneyness/direction, co-terminal $10\text{NC}1 \ge 10\text{NC}2 \ge 10\text{NC}5 \ge \max(\text{Euro})$ ladder monotonicity, cross-fitted LSM out-of-sample lower bound, and `TwoFactorLGM` equivalence to 1F LGM (`G2++` equal-mean-reversion limit) across bonds, swaptions, Bermudans, and AD Greeks. |
| [`test_inflation_jarrow_yildirim.py`](test_inflation_jarrow_yildirim.py) | Jarrow & Yildirim (2003); Mercurio (2005) | Independent closed-form Hull-White variance/covariance integrals for Year-on-Year inflation swap convexity adjustments, $\rho_{rI}$ sensitivity ordering, zero-real-vol collapse to `BlackInflationModel`, and MC convergence for ZCIS & YoY swaps. |
| [`test_xva_ore_analytical_benchmarks.py`](test_xva_ore_analytical_benchmarks.py) | Open Source Risk Engine (ORE Examples 10 & 13); Lichters, Stamm & Gallagher (2015) | Closed-form Black-76 FX-forward Expected Exposure $EE(t)$ and CVA integration, ORE Example 10 bilateral netting benefit, CSA threshold/MTA interpolation, deterministic COLVA leg decomposition & rehypothecation (`reinvestment_rate_ann`), and ORE Example 13 segregated initial margin (`im_segregated=True`) MVA vs. collateralized CVA. |

## Running

```bash
# Via Pytest
uv run pytest tests/external_benchmarks/ -v

# Via Unittest
uv run python -m unittest discover tests/external_benchmarks -v
```
