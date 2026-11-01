# XvaSim Project Tracker

Living status used by human and AI contributors to keep the project's progress visible and current. Update this file whenever work lands (see "How to Update" below).

## Quick Snapshot

| Item | Value |
| :--- | :--- |
| Branch | `main` (in sync with `origin/main`) |
| Package version | 0.1.0 |
| Python | 3.14 (repo requires `>=3.14`) |
| Tests | 483 passing (pytest), dual-runner compatible (unittest) |
| Coverage | 97.3% (floor: 95.0%) |
| Ruff lint | clean |
| Pyrefly type check | clean (0 errors) |
| Last audit | 2026-11-01 |

## Status Legend

- **[x] Done** — completed and verified by the quality gates.
- **[~] In Progress** — actively being worked on.
- **[>] Planned** — queued next.
- **[ ] Backlog** — acknowledged, not yet scheduled.

---

## Milestones

- **Initial commit** — project scaffold, CIR CVA engine, calibration tooling (`cb98270`).
- **Baseline framework** — models, price engine, QMC feature set (`35e51a5`, `5cc1aab`, `1cdb928`).
- **JIT / backend / streaming CVA** — Numba kernels, hardware backends, memory-efficient aggregation (`8922f49`).
- **Modular registry + baseline model suite** — `ModelRegistry`, factory pattern, IR/FX/inflation models (`c63d505`).
- **Credit + FX + pricing expansion** — CIR credit model, Garman-Kohlhagen FX, expanded pricers (`a2080d3`).
- **Pyrefly conformance** — removed redundant `float(...)` casts, modernized `@contextmanager` annotations across models/pricers (`6d1e59a`).
- **Repo hygiene** — expanded `.gitignore`, untracked 107 `*.pyc` + `.coverage` (`62eeac6`, `837fc1e`).
- **Agentic workflow & docs (this change)** — added `AGENTS.md` as the single source of truth, `docs/PROJECT_TRACKER.md`, `docs/FIXES_AND_COVERAGE.md`; removed `GEMINI.md` (reconciled into `AGENTS.md`); new no-legacy-compat policy.
- **Test suite repair** — replaced legacy alias/param imports in 8 test modules to match canonical APIs; 194 tests green before XVA expansion.
- **XVA suite expansion** — `compute_dva`, `compute_fva`, `compute_kva`, `compute_mva`, `compute_total_xva` plus ENE/FE exposure profile keys; FVA decomposed into symmetric FCA/FBA legs.
- **Portfolio & Exposure layer** — `Trade` protocol, `FXForwardTrade`, `FXEuropeanOptionTrade`, `MarketSimulation`, `Portfolio` (netting set), `compute_portfolio_exposure`, `compute_portfolio_xva`; `TwoCurrencyFXModel` gains `domestic_discount_factor`/`foreign_discount_factor`; `FXModel` abstract contract updated.
- **Autodiff Greeks layer** — dependency-free NumPy forward-mode AD engine (`Dual`/`Dual2`), `compute_greeks` with `autodiff`/`closed_form` and pathwise `monte_carlo` methods, `GreeksResult` container (delta/gamma/vega/rho per model seed availability).
- **YoY inflation analytical benchmark** — `benchmark_price_year_on_year_inflation_swap` with exact Black-model forward-CPI pricing and a closed-form Jarrow-Yildirim convexity adjustment (real-rate variance + real/CPI covariance profile); MC pricer now reports `analytical_benchmark_price`/`fair_swap_rate`.
- **Vanilla rates & credit expansion** — FRA, European swaption, and single-name CDS pricers. `price_forward_rate_agreement`/`benchmark_price_forward_rate_agreement` (exact forward-rate valuation), `price_swaption`/`benchmark_price_swaption` (model-agnostic MC; exact LGM benchmark by conditioning on the Gaussian state `x(T_0)` and integrating the exact conditional-discount integrand `P(0,T_0)e^{-\text{slope}\,x+\text{cond}/2-\psi_2/2}` with a kink-aware Gauss-Legendre split at the exercise boundary), and `price_credit_default_swap`/`benchmark_price_credit_default_swap` (survival-curve leg valuation, par-spread extraction, optional IR-model discounting).
- **Options, rates & FX expansion** — Interest-rate cap/floor, STIR interest-rate future, and FX digital option pricers. `price_cap_floor`/`benchmark_price_cap_floor` (exact LGM caplet values by 2D Gauss-Hermite over the bivariate-Gaussian `(x(T_i), I(T_{i+1}))` pair via `_lgm_joint_moments`, deterministic known-fixing caplets, `n_paths=None` exact return), `price_stir_future`/`benchmark_price_stir_future` (exact `E[L]` by 1D Gauss-Hermite over `x(T) ~ N(0, ζ(T))` with no discounting, convexity adjustment reported), and `price_digital_option`/`benchmark_price_digital_option` (cash/asset-or-nothing Garman-Kohlhagen closed form, zero-vol intrinsic fallback, MC over any FX model).
- **COLVA & CSA collateral** — `CSA` collateral specification (`threshold_recv`/`threshold_post`/`mta`/`independent_amount`) and `compute_collateral_balance` in `portfolio.py`; `compute_colva` (funding/remuneration legs) in `cva_engine.py`; `compute_total_xva` and `compute_portfolio_xva` extended with a collateralized exposure and COLVA; `PortfolioExposureResult` gains `collateral_balance`/`collateralized_exposure`/`collateralized_negative_exposure`.
- **Bermudan swaption & exercise-boundary pricing** — `price_bermudan_swaption` / `benchmark_price_bermudan_swaption` in `pricing_engine.py`. Exact LGM benchmark by local rolling `T`-forward-measure state-space backward induction (Gaussian-smoother continuation, kink-aware final quadrature) returning the optimal exercise boundary per date (`exercise_boundary_state`); model-agnostic Longstaff-Schwartz least-squares Monte Carlo with cross-fitted (out-of-sample) policy valuation as a genuine lower bound; `n_paths=None` returns the exact value. The same kink-aware conditional-discount quadrature was applied to `benchmark_price_swaption`, fixing a ~1.1% high bias from integrating across the exercise kink with 2D Gauss-Hermite; the European benchmark now reproduces the single-exercise Bermudan to ~1e-10 relative.
- **FX option smile & RR/BF calibration** — Market quote conversion (`convert_rr_bf_to_strikes_and_vols`), continuous Malz (1997) delta-smile interpolation (`malz_delta_smile`), Heston FX stochastic volatility calibration (`HestonFXModel.calibrate_to_rr_bf`), abstract contract (`FXModel.calibrate_to_rr_bf`), and generic dispatcher (`calibrate_fx_model_to_rr_bf`) in the pricing engine. Supports 25-delta and 10-delta quotes, forward-delta and spot-delta conventions, ATM-forward and delta-neutral straddle (DNS) strike conventions, and discount curve interpolation.

---

## Workstreams

### Foundation & Packaging
- [x] `src/` layout, Hatchling build backend, `uv` lockfile.
- [x] Core deps (numba, numexpr, numpy, scipy) + dev tooling (ruff, pyrefly, pytest, coverage).
- [x] Strict quality gates: 95% coverage floor, Ruff rule set, Pyrefly type strictness.

### Core Engine (backend, QMC, JIT)
- [x] `TensorBackend` abstraction: NumPy, PyTorch, CuPy, JAX, with `use_backend`/`set_backend`.
- [x] Numba `@njit(fastmath=True, nogil=True)` simulation, discount, credit-calibration kernels.
- [x] QMC sequences (Sobol, Halton, LHS, PRNG), thread-safe `QMCSequenceCache`, stateful generator.
- [x] Variance-reduction benchmarking (`compare_t0_npv_fitting`).

### Stochastic Models
- [x] `RiskFactorType` + ABCs: `InterestRateModel`, `CreditModel`, `FXModel`, `InflationModel`.
- [x] `ModelRegistry` + factories (`create_ir_model`, `create_credit_model`, `create_fx_model`, `create_inflation_model`).
- [x] IR: LGM, Hull-White 1F, Vasicek, CIR.
- [x] FX: Two-Currency Multi-Factor, Garman-Kohlhagen, Heston.
- [x] FX option smile & RR/BF calibration: market quote conversion (`convert_rr_bf_to_strikes_and_vols`), continuous Malz (1997) smile (`malz_delta_smile`), Heston calibration (`HestonFXModel.calibrate_to_rr_bf`).
- [x] Credit: CIR hazard rate.
- [x] Inflation: Jarrow-Yildirim, Black CPI Forward.

### Pricing Engine
- [x] Primary Monte Carlo pricers + analytical benchmarks for IRS, FRA, European swaption, Bermudan swaption, cap/floor, STIR future, CDS, XCCY, FX forward/option, FX digital, ZCIS, YoY, CPI option.
- [x] YoY inflation swap analytical benchmark (`benchmark_price_year_on_year_inflation_swap`) with Black exact forward-CPI and JY convexity-adjusted closed form.
- [x] FRA (`price_forward_rate_agreement` / `benchmark_price_forward_rate_agreement`) — exact analytical forward-rate valuation, MC over any IR model.
- [x] European swaption (`price_swaption` / `benchmark_price_swaption`) — model-agnostic MC; exact LGM benchmark by conditioning on `x(T_0)` and integrating the exact conditional-discount integrand with a kink-aware Gauss-Legendre split at the exercise boundary (reproduces the single-exercise Bermudan to ~1e-10).
- [x] Single-name CDS (`price_credit_default_swap` / `benchmark_price_credit_default_swap`) — survival-curve leg valuation, par spread, optional IR discounting, MC default-time sampling.
- [x] Interest-rate cap/floor (`price_cap_floor` / `benchmark_price_cap_floor`) — exact LGM caplet benchmark via 2D Gauss-Hermite over `(x(T_i), I(T_{i+1}))` (`_lgm_joint_moments`), deterministic known fixings, `n_paths=None` exact return.
- [x] STIR future (`price_stir_future` / `benchmark_price_stir_future`) — exact 1D Gauss-Hermite `E[L]` over `x(T) ~ N(0, ζ(T))`, no discounting, convexity adjustment.
- [x] FX digital option (`price_digital_option` / `benchmark_price_digital_option`) — cash/asset-or-nothing Garman-Kohlhagen closed form with zero-vol intrinsic fallback.
- [x] Bermudan swaption (`price_bermudan_swaption` / `benchmark_price_bermudan_swaption`) — exact LGM backward induction on the rolling `T`-forward state with closed-form bonds, kink-aware final quadrature, and `exercise_boundary_state`; model-agnostic LSM Monte Carlo with cross-fitted out-of-sample valuation; `n_paths=None` exact return.
- [x] Model-agnostic IR calibration (`calibrate_ir_model_to_swaptions`).
- [x] Model-agnostic FX calibration (`calibrate_fx_model_to_rr_bf` supporting Heston and Garman-Kohlhagen).
- [x] `PricingResult` dual dict/attribute access.
- [x] Decoupled multi-factor construction (`from_ir_models` / `from_params`).

### CVA Engine
- [x] Path-wise chunked/numexpr CVA aggregation (`compute_cva`, `compute_cva_chunked`).
- [x] Marginal PD from calibrated CIR credit curve (`compute_marginal_pd`).
- [x] Exposure profiling (EE, EPE, ENE, ENE scalar, funding exposure, Max PFE, quantile curves).
- [x] DVA, FVA, KVA, MVA adjustments (`compute_dva`, `compute_fva`, `compute_kva`, `compute_mva`).
- [x] FVA decomposed into symmetric legs: `compute_fva` returns `{fca, fba, fva}` (funding cost on EE + funding benefit on ENE); `compute_total_xva` reports both legs.
- [x] Single-pass full XVA aggregation (`compute_total_xva`) returning component + total values.
- [x] COLVA collateral funding adjustment (`compute_colva`) with funding and remuneration legs, folded into `compute_total_xva`.

### Portfolio & Exposure
- [x] `Trade` protocol (structural), `FXForwardTrade`, `FXEuropeanOptionTrade` (frozen dataclasses).
- [x] `MarketSimulation` (shape-validating frozen dataclass) + `simulate_market`.
- [x] `Portfolio` (netting set with dedup validation) + `compute_portfolio_exposure`.
- [x] `PortfolioExposureResult` dataclass with per-trade MTM, net/gross exposure, negative exposure.
- [x] End-to-end `compute_portfolio_xva`: simulate → aggregate → CIR credit calibration → full XVA ledger + exposure profile.
- [x] `CSA` collateral specification + `compute_collateral_balance`; collateralized exposure and COLVA wired into `compute_portfolio_xva`.
- [x] `TwoCurrencyFXModel` implements `domestic_discount_factor`/`foreign_discount_factor` abstract methods.
- [x] Extended CSA modelling: collateral reinvestment (`reinvestment_rate_ann`) and initial-margin segregation (`im_segregated`) wired into the collateralized XVA ledger.
- [x] Two-factor Gaussian IR / multi-currency LGM extension: `TwoFactorLGM` + `TwoFactorLGMParams` (registry keys `two_factor_lgm`, `two_factor_gaussian`) combining two independent Gaussian factors sharing κ into the combined state $x = x_1 + x_2$ with $\zeta(t) = \zeta_1(t) + \zeta_2(t)$.

### Greeks & Sensitivities
- [x] NumPy forward-mode AD engine: `Dual` (first order) and `Dual2` (second order) with arithmetic, `exp`/`log`/`sqrt`/`erf`/`norm_cdf`/`relu`/`mean` operators.
- [x] `compute_greeks(trade, fx_model, ...)` returning `GreeksResult` (delta, gamma, vega, rho_domestic, rho_foreign) for FX forwards/options.
- [x] Methods: `autodiff`/`closed_form` (analytical AD) and `monte_carlo` (pathwise AD over frozen QMC draws with `std_error`).
- [x] Per-model seed handling: `spot_fx`/`fx_vol_ann`/rate seeds where expressible; `rho=None` for Two-Currency and curve-discounting GK/Heston; `vega=None` for Heston; `gamma=None` for pathwise option Monte Carlo.
- [x] Error contracts: Heston option closed-form `NotImplementedError`, Monte Carlo requires `GarmanKohlhagenFXModel`, unknown `method` raises `ValueError`.
- [x] AD-vs-analytical Black-76 and AD-vs-finite-difference convergence benchmarks.

### Quality, Tests & Hygiene
- [x] 483 tests across unit / integration / benchmarks; dual pytest + unittest.
- [x] Analytical-vs-MC, path-convergence, and AD-vs-analytical/FD Greeks benchmarks.
- [x] 97.3% coverage (above 95.0% floor).
- [x] Git hygiene: `*.pyc`, `.coverage`, caches untracked and ignored.

### Legacy Compatibility Cleanup (new policy)
- [x] Removed the legacy shim `FXLGMParams`; source exports and tests already use only canonical names (`LGMParams`, `CIRHazardRateParams`, `GarmanKohlhagenFXParams`, `TwoCurrencyFXParams`, ...).
- [x] Normalized aliases across code and tests (`price_irs`, `price_fx_forward`, `benchmark_*`, `calibrate_lgm_to_swaptions`, `from_lgm_params`, etc.) — no shorthand or legacy alias remains in `src/` or `tests/`.

### Backlog / Ideas
- [x] Additional XVA metrics: collateral/FVA refinements (full CSA modelling with rehypothecation, initial-margin segregation) — landed via `CSA.reinvestment_rate_ann` and `CSA.im_segregated` (2026-11-01).
- [x] Model: two-factor Gaussian IR / multi-currency LGM extension — landed via `TwoFactorLGM` / `TwoFactorLGMParams` with registry keys `two_factor_lgm`, `two_factor_gaussian` (2026-11-01).
- [ ] Greeks for additional trade types (interest-rate/CPI derivatives) and higher-order / cross-gamma seeds beyond the `spot_fx` diagonal.

---

## Current Focus (In Progress)

- Bermudan swaption & exercise-boundary pricing landed: `price_bermudan_swaption` / `benchmark_price_bermudan_swaption` in `pricing_engine.py` with exact LGM backward induction + `exercise_boundary_state`, model-agnostic cross-fitted LSM Monte Carlo, and `n_paths=None` exact return; 483 tests, coverage 97.3%, all gates green.
- European swaption benchmark fixed: `benchmark_price_swaption` now conditions on the Gaussian state and integrates the exact conditional-discount integrand with a kink-aware Gauss-Legendre split at the exercise boundary, removing a ~1.1% high bias from the old 2D Gauss-Hermite rule; it reproduces the single-exercise Bermudan to ~1e-10.
- COLVA & CSA collateral stable: `CSA` collateral specification + `compute_collateral_balance` in `portfolio.py`, `compute_colva` (funding/remuneration legs) in `cva_engine.py`, collateralized exposure and COLVA wired into `compute_total_xva`/`compute_portfolio_xva`.
- Options, rates & FX expansion stable: interest-rate cap/floor (`price_cap_floor`), STIR interest-rate future (`price_stir_future`), FX digital option (`price_digital_option`).
- Vanilla rates & credit expansion stable: FRA, European swaption, single-name CDS.
- YoY inflation analytical benchmark stable (`benchmark_price_year_on_year_inflation_swap`).
- Portfolio & Exposure layer and end-to-end XVA ledger stable.
- Extended CSA modelling landed (2026-11-01): `CSA` gains collateral reinvestment (`reinvestment_rate_ann`) and initial-margin segregation (`im_segregated`); reinvestment supersedes the collateral remuneration rate in the COLVA leg, and segregation excludes posted IM from CSA netting so the unnetted exposure is funded via MVA; 474 tests, coverage 97.3%, all gates green.
- Two-factor LGM landed (2026-11-01): `TwoFactorLGM` + `TwoFactorLGMParams` registered as `two_factor_lgm` / `two_factor_gaussian`; two independent Gaussian factors share κ with combined state $x = x_1 + x_2$ and summed accumulated variance; unit tests added (9 new) covering init contracts, summed ζ, reduce-to-single-factor equivalence, swaption pricing, bonds, and path simulation; 483 tests, coverage 97.3%, all gates green.
- Next up: backlog ideas — Greeks for additional trade types, extended CSA/rehypothecation follow-ups.

## How to Update

When a task lands:

1. Mark the item `[x]` and add/refresh the milestone line with the commit short-hash.
2. Refresh the Quick Snapshot numbers (test count, coverage, lint/typecheck status).
3. Follow the commit etiquette rules in `AGENTS.md`; never commit doc updates ahead of their code.

## Related Documents

- `AGENTS.md` — authoritative agentic rules, architecture context & standards (single source of truth).
- `README.md` — human-facing feature & usage guide.
- `docs/FIXES_AND_COVERAGE.md` — fixes log and coverage detail.