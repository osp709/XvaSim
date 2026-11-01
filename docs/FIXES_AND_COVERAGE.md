# XvaSim — Fixes & Test Coverage

Log of applied fixes and the current test-coverage picture. Regenerate the coverage numbers with the commands in the "How to Measure Coverage" section; record every fix below.

---

## Fixes Log

| Date | Commit | Description | Scope | Verification |
| :--- | :--- | :--- | :--- | :--- |
| 2026-09-08 | `6d1e59a` | Removed redundant `float(...)` casts on values already statically typed `float` (pyrefly `unnecessary-type-conversion` warnings) across `cva_engine.py`, `qmc.py`, models, and test helpers; changed `use_backend` annotation from `Iterator` to `typing.Generator` and removed redundant `, None, None` args. | `backend.py`, `cva_engine.py`, `qmc.py`, `garman_kohlhagen.py`, `heston.py`, `two_currency.py`, `black_inflation.py`, `jarrow_yildirim.py`, `hull_white.py`, `pricing_engine.py`, `tests/helpers/assertions.py`, `GEMINI.md` | 192/192 tests, coverage 97.6%, Ruff clean, Pyrefly 0 errors |
| 2026-09-08 | `837fc1e` | Repo hygiene: untracked 107 committed `*.pyc` artifacts and `.coverage`; expanded `.gitignore` with Python standard ignores (`__pycache__/`, `*.py[cod]`, caches, virtualenvs). Working-tree tracked file count dropped to 79. (Parent `62eeac6` introduced the `.gitignore`; `837fc1e` performs the actual untracking.) | repository-wide | `git ls-files` contains no `*.pyc`/`.coverage` |
| 2026-09-08 | — | Model naming convention: renamed `CIRParams` → `CIRHazardRateParams` and `GarmanKohlhagenParams` → `GarmanKohlhagenFXParams` to restore 1:1 params/model naming; added `TwoCurrencyFXParams` frozen dataclass with `TwoCurrencyFXModel.from_params` / `params` for API uniformity. | `models/credit/cir.py`, `models/fx/{garman_kohlhagen,two_currency}.py`, `cva_engine.py`, `pricing_engine.py`, package exports, tests, docs | 195/195 tests, Ruff clean, Pyrefly 0 errors |
| 2026-09-09 | — | Test suite repair: replaced legacy aliases (`_cir_survival_probability`, `FXLGMParams`, `from_lgm_params`, `from_components`, `analytical_swaption_price`) with canonical API in 8 test modules; aligned `test_two_currency`/`test_jarrow_yildirim` with `from_ir_models`. | 8 files under `tests/` | 194/194 tests, coverage 98.0%, Ruff clean, Pyrefly 0 errors |
| 2026-09-09 | — | XVA suite expansion: added ENE/FE keys to `compute_exposure_profile`; new `compute_dva`, `compute_fva`, `compute_kva`, `compute_mva`, `compute_total_xva` with chunked/numexpr support; exported from package root; new unit + integration tests. | `cva_engine.py`, `__init__.py`, `tests/unit/cva/test_cva_engine.py`, `tests/integration/test_portfolio_cva_pipeline.py` | 222/222 tests, coverage 98.0%, Ruff clean, Pyrefly 0 errors |
| 2026-09-09 | — | FVA symmetric decomposition: `compute_fva` now returns `{fca, fba, fva}` reporting the funding cost (FCA, positive-exposure leg) and the symmetric funding benefit (FBA, negative-exposure leg) separately; `compute_total_xva` extended with `fca`/`fba` keys (net FVA = FCA + FBA). | `cva_engine.py`, `tests/unit/cva/test_cva_engine.py`, `README.md` | 223/223 tests, coverage 98.0%, Ruff clean, Pyrefly 0 errors |
| 2026-09-09 | — | Legacy cleanup completed: removed residual "legacy"/"backwards-compatible" wording in `pricing_engine.py`; normalized stale alias references across `README.md`, `AGENTS.md`, and `docs/` (`price_irs`, `price_fx_forward`, `from_lgm_params`, `from_components`, `analytical_swaption_price`, `FXLGMParams`, etc.). | `pricing_engine.py`, `README.md`, `AGENTS.md`, `docs/` | 223/223 tests, coverage 98.0%, Ruff clean, Pyrefly 0 errors |
| 2026-09-11 | — | Portfolio & Exposure layer: new `src/xvasim/portfolio.py` with `Trade` structural protocol, `FXForwardTrade`, `FXEuropeanOptionTrade`, `MarketSimulation`, `Portfolio` (netting set), `compute_portfolio_exposure`, `compute_portfolio_xva`; `FXModel` gained abstract `domestic_discount_factor`/`foreign_discount_factor` (implemented on `TwoCurrencyFXModel` via `interpolate_discount_factor`); root exports + 26 unit tests + 5 integration tests. | `portfolio.py`, `__init__.py`, `models/base.py`, `models/fx/two_currency.py`, `tests/unit/portfolio/test_portfolio.py`, `tests/integration/test_portfolio_xva_pipeline.py` | 254/254 tests, coverage 97.4%, Ruff clean, Pyrefly 0 errors |
| 2026-09-11 | — | Autodiff Greeks layer: new `src/xvasim/greeks.py` with NumPy forward-mode AD engine (`Dual`/`Dual2` with chain-rule `exp/log/sqrt/erf/norm_cdf/relu/mean` operators), `compute_greeks(trade, fx_model, method=...)` returning a `GreeksResult` (delta, gamma, vega, rho_domestic, rho_foreign) for FX forwards/options, and per-model seed handling (curve-discounting models drop `rho` seeds, Heston reports `vega=None`, pathwise MC option `gamma=None`); root exports; unit (59) + benchmark (3) tests incl. AD-vs-analytical Black-76 and AD-vs-finite-difference convergence. | `greeks.py`, `__init__.py`, `tests/unit/greeks/`, `tests/benchmarks/test_greeks_autodiff.py` | 305/305 tests, coverage 97.1%, Ruff clean, Pyrefly 0 errors |
| 2026-09-12 | — | YoY inflation analytical benchmark: added `benchmark_price_year_on_year_inflation_swap` (exact Black forward-CPI return `F(t)/F(s)`, and a closed-form Jarrow-Yildirim convexity adjustment `exp(−½Λ_r(t)+½Λ_r(s)+½V_r^{cond}(s,t)−σ_Iσ_rρ_{rI}∫_s^t B_r(u,t)du)` over the Gaussian `B_r(u,T)` kernel with HW/LGM drivers); wired `analytical_benchmark_price`/`fair_swap_rate` into `price_year_on_year_inflation_swap`; unit + statistical convergence tests (incl. Black exactness, JY MC convergence, zero-length periods, LGM drivers, unsupported-driver error). | `pricing_engine.py`, `tests/unit/pricing/test_inflation_pricing.py`, `tests/benchmarks/test_analytical_vs_mc.py` | 313/313 tests, coverage 97.2%, Ruff clean, Pyrefly 0 errors |
| 2026-09-12 | — | Vanilla rates & credit expansion: added FRA (`price_forward_rate_agreement`/`benchmark_price_forward_rate_agreement`, exact forward-rate valuation), European swaption (`price_swaption`/`benchmark_price_swaption`; model-agnostic MC + an exact LGM benchmark evaluated by 2D Gauss-Hermite over the bivariate-Gaussian `(x(T_0), I)` state with closed-form LGM bonds and the `D(0,T_0)=P(0,T_0)e^{−I−ψ₂/2}` discount factor), and single-name CDS (`price_credit_default_swap`/`benchmark_price_credit_default_swap`; survival-curve leg valuation, par-spread extraction, optional IR-model discounting, MC default-time sampling). Fixed the initial swaption benchmark's forward-swap-rate convention to `S_0=(P(0,T_0)−P(0,T_n))/A_0` and replaced its normal (Bachelier) approximation with the exact quadrature. Root exports; unit tests (FRA/swaption/CDS) + 4 convergence benchmarks. | `pricing_engine.py`, `__init__.py`, `tests/unit/pricing/test_fra.py`, `tests/unit/pricing/test_swaption.py`, `tests/unit/pricing/test_cds.py`, `tests/benchmarks/test_analytical_vs_mc.py`, `README.md`, `docs/PROJECT_TRACKER.md` | 349/349 tests, coverage 97.3%, Ruff clean, Pyrefly 0 errors |
| 2026-09-12 | — | Options, rates & FX expansion: added interest-rate cap/floor (`price_cap_floor`/`benchmark_price_cap_floor`) with exact LGM caplet values by 2D Gauss-Hermite over the bivariate-Gaussian `(x(T_i), I(T_{i+1}))` pair (new `_lgm_joint_moments` for cross-time state/integral law, deterministic known-fixing caplets, `n_paths=None` exact return); STIR interest-rate future (`price_stir_future`/`benchmark_price_stir_future`) pricing `100(1−E[L])` with no discounting and an exact 1D Gauss-Hermite `E[L]` over `x(T) ~ N(0, ζ(T))` reporting the convexity adjustment; and FX digital option (`price_digital_option`/`benchmark_price_digital_option`) for cash/asset-or-nothing payoff types with a Garman-Kohlhagen closed form (`Φ(ωd₂)`/`Φ(ωd₁)`) and zero-vol intrinsic fallback. Fixed the 1D Gauss-Hermite normalization in the STIR benchmark (must divide by `√π`, not `π`, in the 1D case) and hardened the FX-digital analytical dispatch so Heston models raise `TypeError` instead of an `AttributeError` on `fx_vol_ann`. | `pricing_engine.py`, `__init__.py`, `tests/unit/pricing/test_cap_floor.py`, `tests/unit/pricing/test_stir_future.py`, `tests/unit/pricing/test_fx_digital.py`, `tests/benchmarks/test_analytical_vs_mc.py`, `README.md`, `docs/PROJECT_TRACKER.md` | 396/396 tests, coverage 97.2%, Ruff clean, Pyrefly 0 errors |
| 2026-10-17 | — | COLVA & CSA collateral: added `CSA` collateral specification (bilateral `threshold_recv`/`threshold_post`, MTA dead-band, `independent_amount`) + `compute_collateral_balance` in `portfolio.py`; `compute_colva` in `cva_engine.py` reporting cost-positive `{colva, colva_funding, colva_remuneration}` legs; `Portfolio` accepts an optional `csa` and `PortfolioExposureResult` gains `collateral_balance`/`collateralized_exposure`/`collateralized_negative_exposure`; `compute_total_xva` gains optional `collateral_balance`/`collateral_rate_ann` (COLVA folded into `total_xva`) and `compute_portfolio_xva` prices the collateralized exposure + COLVA. | `cva_engine.py`, `portfolio.py`, `__init__.py`, `tests/unit/cva/test_cva_engine.py`, `tests/unit/portfolio/test_portfolio.py`, `tests/integration/test_portfolio_xva_pipeline.py`, `README.md`, `docs/PROJECT_TRACKER.md` | 417/417 tests, coverage 97.2%, Ruff clean, Pyrefly 0 errors |
| 2026-10-31 | — | Bermudan swaption & exercise boundary: added `price_bermudan_swaption`/`benchmark_price_bermudan_swaption` with an exact LGM benchmark via local rolling `T`-forward-measure state-space backward induction (`_lgm_bermudan_benchmark`, `_lgm_forward_measure_drift`, `_first_sign_change`) returning `exercise_boundary_state` per date, and a model-agnostic Longstaff-Schwartz LSM (`_lsm_fit_policy`/`_lsm_value_policy`) using cross-fitted out-of-sample valuation to remove look-ahead bias. Fixed three LSM defects found during development: inverted discount ratio, column standardization zeroing the regression intercept, and in-sample policy bias. `n_paths=None` returns the exact LGM value (raises `ValueError` for non-LGM). Root exports; 34 unit tests + a convergence benchmark. | `pricing_engine.py`, `__init__.py`, `tests/unit/pricing/test_bermudan_swaption.py`, `tests/benchmarks/test_analytical_vs_mc.py`, `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md` | 452/452 tests, coverage 97.3%, Ruff clean, Pyrefly 0 errors |
| 2026-10-31 | — | European swaption benchmark quadrature fix: `benchmark_price_swaption` used 32-node 2D Gauss-Hermite over the bivariate-Gaussian `(x(T_0), I)` state, which integrated across the exercise-boundary kink on the payoff and read ~1.1% high on every case (e.g. ATM 1y×2y = 5.931478 vs. the exact 5.864166). Replaced it with the exact conditional-discount 1D integrand `P(0,T_0)e^{-slope·x+cond/2-ψ₂/2}(±V(T_0,x))^{+}` with Gauss-Legendre panels split at the `_first_sign_change` boundary (shared with the Bermudan machinery), plus a deterministic zero-variance fallback. Verified against an independent 400k-node grid (relative error ≤1e-9 over 72 expiry/tenor/strike/direction combinations) and against 60k-path Sobol MC (t = 0.35); the European benchmark now reproduces the single-exercise Bermudan to ~1e-10. Added regression pins, a no-interior-boundary test and a zero-volatility test. | `pricing_engine.py`, `tests/unit/pricing/test_swaption.py`, `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md` | 456/456 tests, coverage 97.3%, Ruff clean, Pyrefly 0 errors |
| 2026-10-31 | — | FX option smile & RR/BF calibration: added `convert_rr_bf_to_strikes_and_vols` (converts market 25-delta and optional 10-delta Risk Reversal and Butterfly quotes to strikes, vols, and Black-Scholes market prices under forward/spot delta and ATM-forward/DNS conventions with discount curves); `malz_delta_smile` (evaluates Malz (1997) continuous delta smile using exact 3-point quadratic or 5-point quartic interpolation); `HestonFXModel.calibrate_to_rr_bf` (calibrates Heston stochastic volatility parameters to match option smiles using Vega-weighted loss with fixed or free mean-reversion kappa); `FXModel.calibrate_to_rr_bf` base contract; and generic `calibrate_fx_model_to_rr_bf` in `pricing_engine.py` dispatching across Heston and Garman-Kohlhagen. Full package exports, 13 new unit tests with validation error, convention, and multi-tenor coverage. | `models/fx/heston.py`, `models/base.py`, `models/fx/__init__.py`, `models/__init__.py`, `pricing_engine.py`, `__init__.py`, `tests/unit/pricing/test_rr_bf_calibration.py`, `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md` | 469/469 tests, coverage 97.3%, Ruff clean, Pyrefly 0 errors |
| 2026-11-01 | — | Extended CSA modelling: added collateral reinvestment (`CSA.reinvestment_rate_ann`) and initial-margin segregation (`CSA.im_segregated`) to the full CSA/XVA stack. Rehypothecation reinvests collateral balances at the annualised rate, superseding the collateral remuneration rate in the COLVA leg (`compute_colva` / `compute_total_xva` `collateral_reinvestment_rate_ann`). Segregation excludes posted initial margin from CSA collateral netting, so the unnetted exposure is carried by the funding/IM stack (MVA); `compute_portfolio_xva` resolves the reinvestment rate from the portfolio CSA and applies the segregation adjustment to the collateralized exposure used in the XVA ledger. Unit + integration tests added; full suite 474/474 passing, coverage 97.3%, Ruff clean, Pyrefly 0 errors. | `portfolio.py`, `cva_engine.py`, `tests/unit/portfolio/test_portfolio.py`, `tests/unit/cva/test_cva_engine.py`, `tests/integration/test_portfolio_xva_pipeline.py`, `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md` | 474/474 tests, coverage 97.3%, Ruff clean, Pyrefly 0 errors |

### Known & Intended Behavior Notes

- **LGM bank-account vs. curve reproduction.** The LGM implementation's path-wise bank account does not reproduce the input curve exactly: direct Monte Carlo of `discount_path` gives `E^Q[D(0,T)] = P(0,T) · (1 + ε(T))` with `ε ≈ +5e-6` at `T=1`, `+1.2e-4` at `T=3`, `+7e-4` at `T=5` (constant `σ=0.8%`, `κ=3%`). This is a property of the model's `short_rate`/`ζ` drift convention, not of the pricers: the analytical `_lgm_state_moments` moments match the simulated mean to `t ≈ 0`. Consequences: (a) payer-receiver parity in `benchmark_price_swaption` holds only to ~`1e-4` relative (the Monte Carlo pricer shares the same bias, so benchmark-vs-MC comparisons remain valid); (b) parity-style tests use an absolute `delta` rather than a tight relative tolerance. Do not "fix" this by changing the quadrature — the optional `kink-aware` integral is exact for the model as implemented.

---

## Test Coverage

### Current Snapshot (measured 2026-10-31)

- Total statements: 4,846; covered: 4,750; missing: 96.
- **Overall coverage: 97.3%** (requirement: `fail_under = 95.0`).
- Branch coverage enabled; both pytest and unittest runners pass.

### Per-Module Coverage

| Module | Coverage | Missing Lines / Branches |
| :--- | :--- | :--- |
| `xvasim/__init__.py` | 100.0% | — |
| `xvasim/backend.py` | 98.4% | 392, 534; branch 502->505, 822->exit |
| `xvasim/cva_engine.py` | 99.0% | 387, 1043 |
| `xvasim/greeks.py` | 95.0% | 75, 140, 149, 160, 169, 301, 386, 394, 399, 516, 545, 588->579, 611-612, 749, 802-803; branch 588->579 |
| `xvasim/jit.py` | 95.4% | 108-109, 116-117, 148, 158 |
| `xvasim/models/__init__.py` | 100.0% | — |
| `xvasim/models/base.py` | 100.0% | — |
| `xvasim/models/credit/__init__.py` | 100.0% | — |
| `xvasim/models/credit/cir.py` | 95.3% | 165-166 |
| `xvasim/models/fx/__init__.py` | 100.0% | — |
| `xvasim/models/fx/garman_kohlhagen.py` | 100.0% | — |
| `xvasim/models/fx/heston.py` | 97.9% | 393, 416-417, 472-473, 689, 696 |
| `xvasim/models/fx/two_currency.py` | 100.0% | — |
| `xvasim/models/inflation/__init__.py` | 100.0% | — |
| `xvasim/models/inflation/black_inflation.py` | 98.0% | 88-93 |
| `xvasim/models/inflation/jarrow_yildirim.py` | 96.6% | 135, 140; branches 272->276, 281->285, 286 |
| `xvasim/models/ir/__init__.py` | 100.0% | — |
| `xvasim/models/ir/cir.py` | 100.0% | — |
| `xvasim/models/ir/hull_white.py` | 100.0% | — |
| `xvasim/models/ir/lgm.py` | 98.5% | 414-415 |
| `xvasim/models/ir/vasicek.py` | 100.0% | — |
| `xvasim/models/registry.py` | 100.0% | — |
| `xvasim/portfolio.py` | 94.3% | 100, 105, 110, 123, 137-138, 375-377, 535, 720-724, 732, 750-751, 950-951 |
| `xvasim/pricing_engine.py` | 96.7% | 257, 263, 346-347, 750-752, 841, 1080, 1310-1320, 1336, 1363-1364, 1371->1374, 1392-1393, 1410-1414, 1453-1456, 1673, 1944-1949, 1970-1978, 3409, 3419->3421, 3561, 3685->3687, 3786, 4427-4438 |
| `xvasim/qmc.py` | 99.0% | branch 585->588; 622 |
| `xvasim/utils.py` | 100.0% | — |
| **TOTAL** | **97.3%** | **96 statements/branches** |

### Modules Needing Attention

The lowest covered modules are the natural targets for the next coverage increase:

- `xvasim/portfolio.py` (94.1%) — unreachable Protocol/property stubs, defensive branches (non-`str` `trade_id`, `netting=False` empty portfolios, horizon/misaligned-credit argument guards, trade shape mismatch).
- `xvasim/jit.py` (95.4%) — pure-Python fallback paths (`108-109, 116-117`) and dispatch branches (`148, 158`).
- `xvasim/models/credit/cir.py` (95.3%) — validation error branches at `165-166`.
- `xvasim/greeks.py` (95.0%) — error/rejection branches (`516, 545, 611-612`), scalar-`Dual2` division (`140, 149`), plain-array `sqrt`/`norm_cdf` branches (`169, 386, 394, 399`), `Dual.__sub__`/`__rmul__` reverse operators (`75, 160`), and `std_error` property branches (`802-803`).

### How to Measure Coverage

```bash
uv run coverage run -m pytest tests/
uv run coverage report -m
```

The report fails the run if coverage drops below 95.0% (`[tool.coverage.report] fail_under = 95`). After measuring, update the per-module table above if numbers moved.