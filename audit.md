# XvaSim Code Audit (Redone — Modular Pricing Build)

**Date:** 2026-12-20  
**Scope:** Read-only audit; no source, test, or documentation changes. Emphasis: implementation correctness, test coverage, efficiency/optimization, and model cutting-edgedness.  
**Repository state:** `git status --short` was clean at audit start. `git log -5` shows `fbd3ea3 refactor: modularize pricing_engine into xvasim.pricing subpackage` at HEAD. This replaces the prior audit written against the old monolithic `pricing_engine.py` state.

## 1. Evidence Base

### Quality gates (re-run on current final state)
| Command | Result |
|---|---|
| `uv run ruff check .` | `All checks passed!` |
| `uv run pyrefly check` | `0 errors (26 suppressed, 124 warnings not shown)` |
| `uv run pytest tests/ -q` | `547 passed, 53 subtests passed in 50.32s` |
| `uv run python -m unittest discover tests` | `Ran 547 tests ... OK` (67.166s) |
| `uv run coverage run -m pytest tests/ -q` | `547 passed, 53 subtests passed in 68.56s` |
| `uv run coverage report -m` | **TOTAL 6308 stmts, 109 miss, 1516 branches, 74 partial, 97.6%** (`fail_under = 95.0`) |

This matches the current snapshot in `docs/PROJECT_TRACKER.md` and `docs/FIXES_AND_COVERAGE.md` (547 tests, 97.6% branch-enabled coverage).

### Current architecture inspected
- Package root/exports: `src/xvasim/__init__.py`, `src/xvasim/pricing/__init__.py`.
- Modular pricing subpackage (`src/xvasim/pricing/`): `common.py`, `calibration.py`, `fx.py`, `inflation.py`, `ir.py`, `bermudan.py`, `credit.py`, `cross_currency.py`.
- Core: `backend.py`, `jit.py`, `qmc.py`, `cva_engine.py`, `portfolio.py`, `greeks.py`, `utils.py`.
- Models: `models/base.py`, `models/registry.py`, `models/ir/*`, `models/credit/cir.py`, `models/fx/*`, `models/inflation/*`.
- Docs/tests: `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md`, `docs/FIXES_AND_COVERAGE.md`, `tests/external_benchmarks/README.md`, `tests/unit/pricing/*`.
- A repository-wide grep found **no Python source imports of removed `xvasim.pricing_engine`**. Remaining `pricing_engine.py` mentions are historical changelog entries in `docs/FIXES_AND_COVERAGE.md`/`docs/PROJECT_TRACKER.md` and the stale pre-redo `audit.md`; those docs references are historical, not live API references.

### Coverage low points on current build
- `src/xvasim/pricing/common.py` — 93.3% (miss `137, 143, 195-196, 213-217, 326-327, 411`; partial model/schedule guard branches).
- `src/xvasim/pricing/fx.py` — 93.7% (miss `71-73, 163, 404, 634-644, 660`; fallback/discount branches).
- `src/xvasim/portfolio.py` — 96.4% (miss assorted validation/fallback branches).
- `src/xvasim/pricing/inflation.py` — 96.2% (miss `52, 269, 541-546, 567-575`).
- `src/xvasim/greeks.py` — 96.1% (guard/fallback branches).
- `src/xvasim/pricing/cross_currency.py` — 95.4% (miss `166-177`, generic-FX-model validation branch).
- `src/xvasim/pricing/bermudan.py` — 99.0%; `pricing/ir.py` — 99.5%; `calibration.py`/`credit.py` — 100%.

## 2. Implementation Correctness

### Strengths / contracts that are sound

- **Pricing modularization is complete and API-compatible.** `src/xvasim/pricing/__init__.py` re-exports all pricing functions/enums/`PricingResult` with sorted `__all__`; `src/xvasim/__init__.py` imports from `.pricing` and preserves the root public API. No Python callers reference the removed `pricing_engine.py`.
- **Shared pricing primitives are centralized cleanly.** `pricing/common.py` contains `OptionType`, `SwapLegType`, `PricingResult`, model/params resolution (`_resolve_fx_model`, `_get_ir_model`, `_get_credit_model`), enum/string parsing, swap-schedule generation, LGM `H`/`zeta` helpers, discount-curve interpolation, instantaneous-forward approximation, and `_first_sign_change`. This reduces copy/paste risk across pricers.
- **`PricingResult` contract is preserved.** It remains a `dict[str, Any]` subclass with dual attribute/dict access (`res.price`, `res["price"]`), optional `std_error`, optional `analytical_benchmark_price`, and readable `__repr__` (`pricing/common.py`).
- **IR analytics remain mathematically careful.** `pricing/ir.py` retains:
  - exact LGM state-pair moments `_lgm_state_moments` for `(x(T), I(T))`;
  - `_lgm_swaption_benchmark` with kink-aware 90-node Gauss-Legendre panels split at `_first_sign_change`, not global Gauss-Hermite over the payoff kink;
  - `_lgm_joint_moments`/`_lgm_caplet_benchmark` with bivariate Gaussian quadrature for cap/floor;
  - documented LGM curve-reproduction bias as intended behavior (`docs/FIXES_AND_COVERAGE.md`).
- **Bermudan pricer retains both high-quality paths.** `pricing/bermudan.py` implements:
  - exact LGM state-space backward induction (`_lgm_bermudan_benchmark`) with rolling `T`-forward drift, Gauss-Hermite continuation on a cubic-spline grid, and `exercise_boundary_state`;
  - cross-fitted Longstaff-Schwartz LSM (`_lsm_fit_policy`, `_lsm_value_policy`) that fits on one half and values on the other, producing an out-of-sample lower bound rather than in-sample biased pricing.
- **FX pricers are more defensive than the old audit noted.** The old broad `except Exception` around analytical benchmark enrichment in FX option/digital pricing is no longer present: `pricing/fx.py` now catches only `(TypeError, NotImplementedError)` at the benchmark calls (`~424-425`, `~687-688`). This is a genuine improvement in error observability.
- **Cross-currency and credit pricing are systematic.** `pricing/cross_currency.py` supports fixed/floating combinations, notional exchanges, fair rates/spreads, and analytical vs MC paths. `pricing/credit.py` uses survival-curve leg PVs, par spread, optional IR discounting, and explicit validation of recovery/maturity/coupon inputs.
- **Modular IR/FX/inflation composition still uses measure-aware drift.**
  - `TwoCurrencyFXModel.simulate_paths` (`models/fx/two_currency.py`) now delegates rate stepping to `step_state(..., quanto_corr_vol=rho_f_fx * fx_vol_ann)` instead of the prior nested 2-point `simulate_paths` call, then applies domestic/foreign short-rate differentials to FX log-spot.
  - `JarrowYildirimModel.simulate_paths` (`models/inflation/jarrow_yildirim.py`) similarly uses `step_state(..., quanto_corr_vol=rho_r_cpi * cpi_vol_ann)` for real-rate quanto drift under the nominal measure.
- **Heston conditional valuation remains a key strength.** `HestonFXModel.closed_form_option_price` uses the Little Heston Trap characteristic function with bounded `quad`; `conditional_option_price` is vectorized, uses Lewis (2001) Fourier pricing with a Black-Scholes control variate, clamps spot/variance/discount factors to safe values, and collapses to exact deterministic-variance Black-76 when `sigma_v < 1e-6` (`models/fx/heston.py`).
- **XVA/CSA semantics remain consistent.** `cva_engine.py` implements CVA/DVA/FVA(FCA+FBA)/KVA/MVA/COLVA and `compute_total_xva` single-pass aggregation. `portfolio.py` handles CSA thresholds/MTA/IA/reinvestment and segregated IM by excluding IM from CSA netting while retaining it in the MVA funding stack (`compute_portfolio_xva`, lines ~2150-2203).
- **Docs are current for the new architecture.** `README.md` module map and API table refer to `src/xvasim/pricing/`; `docs/PROJECT_TRACKER.md` and `docs/FIXES_AND_COVERAGE.md` record the modularization and the 547/97.6% snapshot.

### Correctness risks / caveats

- **LGM calibration uses an ATM-normal-vol approximation, not an exact swaption repricing.** `pricing/calibration.py::_swaption_price_normal` computes model and market Bachelier prices at ATM (`phi_0 = 1/sqrt(2pi)`) from annuity-weighted `H` dispersion. This is appropriate for ATM normal vol bootstrapping but should not be mistaken for exact non-ATM calibration; the docstring says “approximated by annuity-weighted H-function dispersion”.
- **FX calibration is vega-weighted but still local-optimizer dependent.** `HestonFXModel.calibrate_to_rr_bf` (`models/fx/heston.py`) constructs a vega-normalized least-squares objective over quote pillars, bounds parameters, and uses L-BFGS-B; failure handling is `if not success and fun > 1e-2`. This is reasonable, but multi-start/global search is absent, so poor initial guesses or unusual surfaces can land in local minima. External RR/BF benchmarks help validate typical cases.
- **Heston semi-analytical integration has fixed truncation.** `closed_form_option_price` integrates `u ∈ [0, 100]` with `quad(..., limit=100)` for both characteristic-function probabilities. For extreme maturities/vols this truncation could matter; literature benchmarks cover standard cases, but a tail-error diagnostic or adaptive high-u check would be safer.
- **`_ir_b_kernel_profile` restricts YoY convexity to Gaussian IR drivers.** `pricing/inflation.py::_ir_b_kernel_profile` supports only `LGMModel` and `HullWhite1FModel`; Vasicek/CIR real-rate drivers in JY will raise `ValueError`. This is documented behavior (`docs/FIXES_AND_COVERAGE.md`) but is a coverage model-combination limitation.
- **Deterministic/intrinsic fallbacks can silently simplify pricing.** Examples: `pricing/fx.py` lines 71-73 and 163 use unit discount factors when an FX model lacks domestic/foreign discount accessors; `pricing/inflation.py` lines 52, 567-575 fall back to `p_nom = 1.0` and intrinsic value for non-Black/JY inflation models. These are deliberate “best effort” branches but can misprice if reached unexpectedly; they are among the lowest-covered lines.
- **`price_cross_currency_swap` uses structural duck-typing for generic `FXModel`.** Lines 166-177 cast any `FXModel` with `domestic_ir_model`/`foreign_ir_model` attributes to `TwoCurrencyFXModel`. If a custom FX model exposes only those attributes but not the rest of the two-currency interface, later `simulate_paths`/`spot_fx` access may fail. This branch is currently uncovered (`cross_currency.py:166-177`).
- **`STIR` analytical fallback for non-LGM, `n_paths=None` uses forward rate directly.** `pricing/ir.py:1323` returns `forward_rate` as expected rate for non-LGM models in the benchmark path. That is a documented simplification (“no convexity adjustment” implied), but users should not interpret it as model-specific analytics.
- **Discounting semantics across IR models still differ by design** (now explicitly documented in `docs/FIXES_AND_COVERAGE.md`): LGM/TwoFactorLGM/HW1F are curve-anchored/discount-calibrated, while Vasicek/CIR are model-native with supplied curves used only by `interpolate_discount_factor`. This is clear in docs but remains a practical misuse risk in pricing/exposure code.
- **Pyrefly still reports suppressed/warning debt.** `0 errors` is good, but `26 suppressed, 124 warnings not shown` conflicts with AGENTS’ “without suppressed warnings” ideal in a strict reading; warning debt can hide typing drift in newly split modules.

## 3. Test Coverage Assessment

### What is strong
- **All required quality gates pass on the current clean tree**, including both pytest and unittest discovery (547 tests each).
- **Branch-enabled coverage is high and stable:** 97.6% (6308 statements, 1516 branches, 74 partial).
- **Pricing refactor is well covered by targeted tests:** `tests/unit/pricing/` has per-module/per-instrument tests (`test_ir*` via `test_irs.py`, `test_cap_floor.py`, `test_swaption.py`, `test_bermudan_swaption.py`, `test_stir_future.py`, `test_fra.py`, `test_xccy.py`, `test_cds.py`, `test_fx_pricing.py`, `test_fx_digital.py`, `test_inflation_pricing.py`, `test_lgm_calibration.py`, `test_rr_bf_calibration.py`, `test_pricing_result.py`, `test_pricing_engine_internals.py`). Tests import `xvasim.pricing` and internals directly, matching the new layout.
- **Benchmarks/external validation remain substantive:** `tests/benchmarks/` MC-vs-analytical and AD-vs-FD; `tests/external_benchmarks/` references literature/ORE/QuantLib-style cases (Andersen 2008, Reiswich-Wystup/Malz, Brigo-Mercurio/LGM, JY 2003, ORE Examples 10/13) per `tests/external_benchmarks/README.md`.
- **Critical pricers have near-perfect coverage:** `pricing/ir.py` 99.5%, `bermudan.py` 99.0%, `credit.py`/`calibration.py` 100%.

### Gaps / risk areas
- **Lowest coverage is now concentrated in fallbacks/guards**, especially `pricing/common.py` (93.3%) and `pricing/fx.py` (93.7%), plus `pricing/inflation.py`, `portfolio.py`, `greeks.py`, and `cross_currency.py`.
- **Specific uncovered/risky branches worth tests:**
  - `common.py`: `_resolve_fx_model` None/type errors (137, 143), `_resolve_option_type` non-str/enum type error (213-217), `_compute_zeta` degenerate segment (326-327), `_first_sign_change` equal-value guard (411).
  - `fx.py`: unit-df fallback (71-73, 163), two-currency MC branch around 634-644, non-discount-capable model fallback (660).
  - `cross_currency.py:166-177`: generic `FXModel` duck-typing success/failure path.
  - `inflation.py:52, 541-546, 567-575`: non-Black/JY zero-variance/intrinsic fallbacks.
  - `greeks.py`: AD/FD guard branches and Heston MC unsupported-path errors remain ~96.1% covered.
  - `jit.py`: pure-Python fallback (`123-124`) still uncovered—JIT-disabled environment parity should be tested explicitly.
- **Model-combination coverage caveat:** tests visibly cover HW/LGM combinations for `TwoCurrencyFXModel`/`JarrowYildirimModel`; newer `step_state(..., quanto_corr_vol=...)` paths should be regression-tested across all supported IR backends (Vasicek/CIR/CIR-hazard not relevant here) to confirm no behavior regression from the refactor.
- **Docs historical references are acceptable but easy to misread.** `docs/FIXES_AND_COVERAGE.md` changelog rows still say `pricing_engine.py` for older milestones; that is historically correct, but readers searching current paths may be confused. No code/API break results from this.

## 4. Code Efficiency / Optimization

### Positive
- **Modularization improves maintainability and test locality.** Smaller units (`ir.py`, `fx.py`, etc.) make hot-spot analysis and focused tests easier; all public APIs remain stable.
- **Numba kernels for hot simulation/calibration remain in `jit.py`**, with Python fallback (`NUMBA_DISABLE_JIT`).
- **Cross-asset stepping was improved.** `TwoCurrencyFXModel` and `JarrowYildirimModel` now call `step_state(..., quanto_corr_vol=...)` rather than nested per-step `simulate_paths` calls for non-LGM IR legs; this removes a notable inefficiency from the prior audit.
- **Chunked XVA + single-pass aggregation remain effective.** `compute_cva_chunked`, `compute_cva(..., chunk_size=...)`, and `compute_total_xva` reduce peak memory and redundant scans; numexpr is optional.
- **QMC infrastructure remains production-useful.** Sobol/Halton/LHS/PRNG, scrambling, antithetics, Brownian increments, and `QMCSequenceCache` support bump-and-reval workloads.
- **Analytic/conditional shortcuts reduce MC burden** for LGM IR options, Heston pathwise portfolio options, and many `benchmark_price_*` routines.

### Bottlenecks / opportunities (prioritized)
1. **Heston Fourier pricing cost.** `closed_form_option_price` uses `quad` up to `u=100`; `conditional_option_price` uses a fixed Lewis `u_grid` per vectorized path batch. Batching/vectorizing characteristic-function evaluations is already partly done, but calibration/conditional valuation can still dominate runtime. Consider caching/piecewise grids and tuned per-maturity bounds.
2. **Python loops in IR state stepping and integration helpers.** `HullWhite1FModel`, `VasicekModel`, `CIRInterestRateModel`, and `pricing/inflation.py::_integrated_real_rate_variance` / `_integrated_real_cpi_covariance` use Python loops over steps/grids; converting to vectorized/Numba kernels would help large workloads.
3. **Repeated allocation in pricers/XVA.** Several pricers stack/allocate full path arrays (`p_at_expiry`, `x_paths`, `df_paths`, exposure temporaries). Single-pass/fused evaluation remains a worthwhile optimization target.
4. **Coverage/fallback branches may hide expensive wrong paths.** Unit-discount and intrinsic-value fallbacks in `fx.py`/`inflation.py` are cheap but semantically weak; tests should either justify or eliminate them rather than leave them as silent defaults.
5. **Greeks scale by bump count and path count.** This is inherent; document recommended `n_paths`/settings per trade class, and keep Heston MC-Greeks unsupported-path behavior explicit.

## 5. Model Cutting-Edgedness

### Modern/strong
- **Wide asset-class coverage:** IR (LGM 1F/2F, HW1F, Vasicek, CIR), Credit (CIR hazard), FX (TwoCurrency, GK, Heston with RR/BF smile calibration), Inflation (JY, Black).
- **Measure-aware cross-asset composition:** FX and inflation quanto drifts are explicit; JY convexity adjustment has dedicated analytics.
- **Advanced option numerics:** kink-aware LGM swaption quadrature, exact LGM Bermudan backward induction, cross-fitted LSM lower bound, Heston Little Heston Trap + Lewis/BS-control-variate conditional pricing.
- **Practical XVA depth:** full CVA/DVA/FCA/FBA/FVA/KVA/MVA/COLVA ledger, CSA thresholds/MTA/IA/reinvestment/segregated IM, portfolio netting, multi-asset trades.
- **AD/Greeks:** forward-mode `Dual`/`Dual2` with full Hessian propagation including LGM boundary movement derivatives.

### Not frontier (practical limitations)
- **IR dynamics remain short-rate/LGM-centric**: no LMM/SABR-LMM, general HJM/Cheyette, stochastic tenor basis, or OIS-multi-curve discounting/forecasting separation.
- **Credit is intensity-only CIR**: no structural/jump-default/copula portfolio credit or explicit WWR/RWR coupling.
- **Volatility coverage is limited**: Heston FX, Black/lognormal inflation; no local-stochastic vol, SABR rates/inflation smiles, or joint stochastic-rates/stochastic-vol calibration framework.
- **XVA methodology is practitioner-classic**: no SIMM/CCR capital dynamics, dynamic IM model beyond PFE scaling, WWR/RWR copulas, replication/hedging XVA, or capital projection dynamics.
- **Acceleration is not backend-native in core paths**: `TensorBackend` exists, but simulation/pricing/XVA are primarily NumPy/Numba/Python loops.

## 6. Actionable Recommendations (No Code Changes)

1. **Add regression tests for the modularization boundary:** root imports, `pricing/__init__` exports/sorted `__all__`, no legacy `pricing_engine` alias, and one end-to-end pipeline through each instrument family using `xvasim.pricing` paths.
2. **Close fallback branch gaps:** add targeted tests/validation for `common.py` resolution errors, FX unit-df fallbacks, generic XCCY FX duck-typing, JY/inflation zero-variance/intrinsic fallbacks, Heston calibration failure/edge cases, and `jit.py` pure-Python fallback parity.
3. **Tighten silent defaults:** consider making unit-discount/intrinsic fallbacks explicit warnings or errors so users cannot accidentally get simplified pricing from unsupported models.
4. **Heston performance/stability review:** profile calibration and `conditional_option_price`; add tail-truncation diagnostics to the semi-analytical integrator and consider adaptive/multi-start calibration strategies.
5. **Document model semantic boundaries in user-facing docs:** LGM curve-reproduction bias, model-native vs curve-consistent IR discounting (already in `docs/FIXES_AND_COVERAGE.md`), Heston MC-Greeks unsupported path, and YoY convexity driver restrictions.
6. **Pyrefly warning debt:** triage the 26 suppressions/124 hidden warnings so the project can approach AGENTS’ “without suppressed warnings” gate wording.
7. **Keep docs synchronized after the split:** future changelog rows can say “formerly `pricing_engine.py`” to reduce ambiguity while preserving history.

## 7. Bottom Line

The current build is clean and healthier than the prior audited state: the monolithic pricer has been fully replaced by a modular `xvasim.pricing` subpackage with stable exports, all quality gates pass (pytest/unittest 547 tests, 97.6% branch coverage), and the FX benchmark fallback has been narrowed from broad exception swallowing to specific exceptions. Correctness-sensitive IR/Bermudan/Heston/XVA implementations remain strong and well benchmarked.

Residual risk is concentrated in **fallback/guard branches** (`pricing/common.py`, `fx.py`, `inflation.py`, `cross_currency.py`), **Heston calibration/integration stability and cost**, **semantic differences between IR model discounting conventions**, and **type-warning debt**. These are improvement areas rather than failing gates; the library is solid for its declared scope and remains modern for a compact CPU-based XVA/pricing framework.
