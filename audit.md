# XvaSim Code Audit

**Date:** 2026-12-20  
**Scope:** Read-only audit (no code changes). Emphasis: implementation correctness, test coverage, code efficiency/optimization, model cutting-edgedness.  
**Workspace:** `D:\Projects\XvaSim` (git repo; pre-existing local modifications/untracked files present, not produced by this audit).

## 1. Evidence Base

### Files inspected (representative)
- Project/config/docs: `pyproject.toml`, `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md`, `docs/FIXES_AND_COVERAGE.md`, `tests/external_benchmarks/README.md`, `tests/conftest.py`.
- Core package: `src/xvasim/__init__.py`, `src/xvasim/backend.py`, `src/xvasim/utils.py`, `src/xvasim/qmc.py`, `src/xvasim/jit.py`, `src/xvasim/pricing_engine.py`, `src/xvasim/cva_engine.py`, `src/xvasim/portfolio.py`, `src/xvasim/greeks.py`.
- Model contracts/registry: `src/xvasim/models/base.py`, `src/xvasim/models/registry.py`.
- Representative models: `src/xvasim/models/ir/lgm.py`, `src/xvasim/models/ir/two_factor_lgm.py`, `src/xvasim/models/ir/hull_white.py`, `src/xvasim/models/ir/vasicek.py`, `src/xvasim/models/ir/cir.py`, `src/xvasim/models/credit/cir.py`, `src/xvasim/models/fx/two_currency.py`, `src/xvasim/models/fx/garman_kohlhagen.py` (refs), `src/xvasim/models/fx/heston.py`, `src/xvasim/models/inflation/jarrow_yildirim.py`, `src/xvasim/models/inflation/black_inflation.py` (refs).

### Quality gates (reported from in-session run)
| Command | Result |
|---|---|
| `uv run ruff check .` | Passed (clean) |
| `uv run pyrefly check` | `0 errors (26 suppressed, 124 warnings not shown)` |
| `uv run pytest tests/ -q` | `536 passed, 53 subtests passed in 30.72s` |
| `uv run coverage run -m pytest tests/ -q` + `uv run coverage report -m` | `536 passed, 53 subtests passed`; **TOTAL 6211 stmts, 128 miss, 1520 branches, 87 partial, 97.1%** (`fail_under = 95.0`) |

### Coverage low points (from report)
- `src/xvasim/models/credit/cir.py` — 95.3% (miss lines: 165-166)
- `src/xvasim/jit.py` — 95.4% (miss lines: 108-109, 116-117, 148, 158)
- `src/xvasim/portfolio.py` — 95.4%
- `src/xvasim/greeks.py` — 95.6%
- `src/xvasim/pricing_engine.py` — 96.9%

### Workspace consistency note (pre-existing)
The working tree already contained unrelated local changes/untracked files before this audit (not modified by this audit): modified `AGENTS.md`, `README.md`, `docs/FIXES_AND_COVERAGE.md`, `docs/PROJECT_TRACKER.md`, `src/xvasim/__init__.py`, `src/xvasim/greeks.py`, `src/xvasim/models/fx/heston.py`, `src/xvasim/portfolio.py`, `tests/integration/test_portfolio_xva_pipeline.py`, `tests/unit/models/fx/test_heston.py`, `tests/unit/portfolio/test_portfolio.py`; untracked `tests/external_benchmarks/`, `tests/unit/portfolio/test_portfolio_multi_asset.py`. Findings are based on this working state.

## 2. Implementation Correctness

### Strengths / contracts that appear sound
- **Model abstraction & registry are coherent.** `src/xvasim/models/base.py` defines clear ABC contracts (`InterestRateModel.simulate_paths/discount_path/zero_coupon_bond/short_rate`, `FXModel.simulate_paths`, `InflationModel.simulate_paths`, `CreditModel.survival_probability/calibrate_from_spreads`). `ModelRegistry` (`src/xvasim/models/registry.py`) validates registration/lookup and exposes `create_ir_model`/`create_credit_model`/`create_fx_model`/`create_inflation_model` + `list_available_models`. Public exports are wired through package `__init__` files (root `__all__` sorted).
- **LGM core math matches documented conventions.** `src/xvasim/models/ir/lgm.py` implements `H`, `zeta` (quadrature with `quad`, Simpson fallback), `phi`, curve-anchored `discount_path` (`P(0,T)/P(0,t)*exp(-H*x - 0.5*H^2*zeta)`) and exact Gaussian state stepping in `simulate_paths`. The known bank-account-vs-curve reproduction bias (`~5e-6 @ 1Y`, `~7e-4 @ 5Y`) is explicitly documented as intended in `docs/FIXES_AND_COVERAGE.md` (not a quadrature bug).
- **Two-factor LGM composition is structurally correct.** `src/xvasim/models/ir/two_factor_lgm.py` shares `kappa_ann`, composes `x = x1 + x2`, `zeta = zeta1 + zeta2`, and delegates discount/bond logic to an effective single-factor `LGMModel` (`sigma_ann = sqrt(s1^2 + s2^2)`), preserving the LGM analytic-pricer compatibility.
- **Swaption/Bermudan numerics show care for known traps.** `src/xvasim/pricing_engine.py` uses conditional discounting with bivariate `(x(T), I(T))` Gaussian treatment (`_lgm_swaption_gauss_hermite_integral`, `_lgm_gauss_hermite_nodes`), splits Gauss-Legendre panels at the exercise kink (`_first_sign_change`, used by `benchmark_price_swaption`), and implements cross-fitted LSM for Bermudan MC (`price_bermudan_swaption`, `[1, s, s^2, x, x^2]` basis) with analytic LGM path when `n_paths is None` (`benchmark_price_bermudan_swaption` state-space backward induction / Gauss-Hermite continuation). This aligns with AGENTS invariants.
- **FX/inflation quanto drift is explicit and measure-aware.** `TwoCurrencyFXModel.simulate_paths` (`src/xvasim/models/fx/two_currency.py`) applies foreign-rate quanto drift `-sigma_f * rho_{f,fx} * sigma_fx` under the domestic measure (LGM branch; generic branch adjusts diffusion via correlated increment). `JarrowYildirimModel.simulate_paths` (`src/xvasim/models/inflation/jarrow_yildirim.py`) applies real-rate quanto drift `-sigma_r * rho_{r,cpi} * sigma_cpi` under the nominal measure. Both support LGM and generic IR-model stepping.
- **Heston has a dedicated conditional-valuation path.** `HestonFXModel.conditional_option_price` (`src/xvasim/models/fx/heston.py`) uses Lewis (2001) / Little Heston Trap Fourier quadrature with a Black-Scholes control variate and collapses to Black-76 with integrated variance when `sigma_v < 1e-6` (`_conditional_black76_price`). Portfolio valuation dispatches Heston options through this conditional pricer (used by `portfolio.py` trade valuation paths), which is the right design for pathwise exposure conditioning.
- **XVA aggregation math is internally consistent.** `src/xvasim/cva_engine.py` provides exposure profiling (`compute_exposure_profile`), marginal PD extraction (`_marginal_pd_from_survival`), chunked/numexpr CVA/DVA/FVA/KVA/MVA/COLVA, and a single-pass `compute_total_xva` that reuses shared terms. `compute_fva` decomposes into `fca`/`fba`/`fva`; `compute_colva` decomposes into `colva_funding`/`colva_remuneration` and applies `collateral_reinvestment_rate_ann` when positive.
- **CSA/portfolio plumbing matches stated semantics.** `CSA` (`src/xvasim/portfolio.py`) includes thresholds, MTA dead-band, independent amount, reinvestment/remuneration rates, and `im_segregated`. `compute_portfolio_xva` excludes segregated IM from CSA netting when `im_segregated` is true (reconstructs collateralized exposure from `net_mtm - (collateral_balance - segregated_im)`) while still pricing IM funding via MVA (`im_scaling`, `im_percentile`). `compute_collateral_balance` applies the MTA as a no-transfer dead-band.

### Correctness risks / caveats (evidence-backed)
- **Broad exception swallowing hides root causes (pricing benchmark enrichment).** `price_foreign_exchange_option` and `price_digital_option` in `src/xvasim/pricing_engine.py` catch `except Exception` around analytical benchmark computation (around lines ~1100 and ~1363) and silently return `analytical_benchmark_price=None`. This preserves MC pricing but can mask model/parameter/implementation bugs and makes regressions less visible.
- **Discounting/simulation semantics differ across IR models (by design, but easy to misuse).**
  - `HullWhite1FModel.discount_path` (`src/xvasim/models/ir/hull_white.py`) uses trapezoidal integration of simulated short rates (path approximation), while `zero_coupon_bond` is analytic/curve-consistent.
  - `VasicekModel`/`CIRInterestRateModel` (`src/xvasim/models/ir/vasicek.py`, `src/xvasim/models/ir/cir.py`) accept `discount_curve_yrs/discount_factors` fields but `simulate_paths`/`discount_path` are model-native (no curve-restoring shift analogous to HW1F/LGM anchor handling). This is not inherently wrong, but users can mix "model-consistent" and "curve-consistent" discounting unintentionally.
- **Generic non-LGM IR leg stepping in multi-asset models is a correctness/perf risk area.** `TwoCurrencyFXModel.simulate_paths` and `JarrowYildirimModel.simulate_paths` use a per-step 2-point `simulate_paths(...)` call for non-LGM IR legs (generic branch). This assumes the non-LGM model supports the small-step `dw`-driven call pattern consistently and is expensive; inspected tests visibly cover HW/LGM combinations more than Vasicek/CIR-as-foreign/real-leg combinations.
- **Heston MC remains discretization-sensitive.** `HestonFXModel.simulate_paths` uses Euler full-truncation variance clamping (`np.maximum(v_paths[:, step], 0.0)`) and Euler log-spot stepping; accuracy depends on `n_steps` (benchmarks exist, but coarse user settings can bias MC paths). The analytic/conditional pricers provide strong references.
- **`compute_cva` / XVA time-grid contract assumes interval differencing from the provided grid.** `src/xvasim/cva_engine.py` builds `dt` via `np.diff(times)` and drops `t=0` contribution (`marginal_pds` on `times[1:]`). This is standard for exposure profiles but should remain an explicit contract (a non-zero-start grid is interpreted as intervals between supplied points).
- **Potential shape footgun in `compute_portfolio_xva` deterministic/no-IR branch.** In `src/xvasim/portfolio.py`, when no IR states are simulated and an FX model is present, `dom_df` is assigned as a 1D array (`fx_model.domestic_discount_factor(times_arr)`) before later indexing as `sim_res.domestic_df_paths[:, 1:]`. Normal `simulate_market` paths construct 2D arrays, so current flows are likely safe, but the branch shape is inconsistent and deserves a regression test/guard.

## 3. Test Coverage Assessment

### What is strong
- **Healthy gate status:** pytest passes (`536 passed, 53 subtests`) and coverage is high (97.1% total, branch coverage enabled by config).
- **Test structure matches project conventions:** `tests/unit/` mirrors modules (models/pricing/cva/portfolio/greeks/qmc/jit/backend/utils), plus `tests/integration/` and `tests/benchmarks/`. `tests/conftest.py` centralizes deterministic fixtures/reusable models.
- **External benchmark layer is substantive (not just smoke tests).** `tests/external_benchmarks/README.md` documents references including Andersen (2008), Lewis/Albrecher Heston validation, Reiswich-Wystup/Malz FX smile, Brigo-Mercurio/LGM, Burgard-Kjaer FVA, Gregory/Hull-White XVA identities, and ORE/CSA/COLVA analytic checks.
- **Important invariants appear exercised by named tests/areas:** quant-finance invariants, cross-model simulation, portfolio XVA pipeline, multi-asset portfolio, Greeks (incl. two-factor/CSA paths), QMC/cache/reproducibility, backend fallback, and LSM/Bermudan behavior.

### Gaps / risk areas
- **Lowest-covered modules deserve targeted branch tests (per report):**
  - `src/xvasim/models/credit/cir.py` (95.3%, 165-166): likely an edge/error/calibration branch.
  - `src/xvasim/jit.py` (95.4%, 108-109, 116-117, 148, 158): likely Numba-unavailable/fallback/exception branches; parity risk across environments (`NUMBA_DISABLE_JIT` vs JIT-enabled).
  - `src/xvasim/portfolio.py` (95.4%): large branch surface (trade valuation, CSA/IM segregation, market assembly fallbacks).
  - `src/xvasim/greeks.py` (95.6%): AD/FD paths and unsupported-model/error branches.
  - `src/xvasim/pricing_engine.py` (96.9%): broad API surface; remaining misses likely rare branches/fallbacks.
- **Behavioral gaps not fully evidenced by inspected tests:**
  - Generic non-LGM IR legs inside `TwoCurrencyFXModel` / `JarrowYildirimModel` (quanto + per-step nested simulation path), especially Vasicek/CIR combinations.
  - `compute_portfolio_xva` fallback/shape combinations where IR paths are absent or discount-factor source changes.
  - Silent analytical-benchmark fallback paths in pricing (`except Exception`) may pass tests while dropping diagnostics.
- **Type-warning debt:** `pyrefly` reports `0 errors` but also `26 suppressed, 124 warnings not shown`. This is not a functional failure, but warning/suppression volume can hide interface drift in numerically sensitive APIs.

## 4. Code Efficiency / Optimization

### Positive
- **Numba kernels for hot paths:** `src/xvasim/jit.py` provides cached kernels (`fastmath=True`, `nogil=True`) for Vasicek/CIR simulation, discount-path integration, CIR calibration objective/survival, and a generic `simulate_model_paths_kernel`; pure-Python fallback is supported (`NUMBA_DISABLE_JIT`).
- **Chunked XVA aggregation:** `compute_cva_chunked` / `compute_cva(..., chunk_size=...)` and single-pass `compute_total_xva` reduce peak memory and avoid repeated exposure scans.
- **Optional Numexpr acceleration:** used in CVA/DVA/FVA/KVA/MVA/COLVA aggregation paths (`use_numexpr` + availability checks).
- **QMC infrastructure is practical:** `src/xvasim/qmc.py` provides Sobol/Halton/LHS/PRNG selection, antithetics, Brownian-increment generation, and `QMCSequenceCache` (LRU + copy-on-return) for bump-and-reval style workflows.
- **Analytical/conditioning shortcuts reduce Monte Carlo load:** LGM analytic swaption/cap/floor/STIR/Bermudan paths; Heston conditional Fourier pricing/control variate for pathwise option valuation.

### Bottlenecks / opportunities (prioritized)
1. **Per-step Python loops in simulation-heavy models/assemblers** (`ir/hull_white.py`, `vasicek.py`, `cir.py` Monte Carlo paths; step loops in `fx/two_currency.py`, `inflation/jarrow_yildirim.py`). For large `n_paths * n_steps`, vectorized/Numba multi-factor stepping would help materially.
2. **Nested per-step `simulate_paths` calls for non-LGM legs** in `TwoCurrencyFXModel` / `JarrowYildirimModel` (generic IR branch). This is likely the biggest avoidable cost in cross-asset simulation and also increases model-interface fragility.
3. **Allocation/copy overhead in XVA/pricing paths.** Several routines allocate temporaries (`np.maximum`, repeated `np.asarray`, copies when mutating exposure inputs). `compute_total_xva` already consolidates work; similar internal fusion/shared-evaluator reuse could reduce memory bandwidth.
4. **Heston calibration / conditional pricing CPU cost.** `calibrate_to_rr_bf` builds dense quote sets and runs L-BFGS-B over repeated characteristic-function pricing; `conditional_option_price` performs per-path quantile clipping and per-element Fourier `quad` integration. Batching/vectorized quadrature or bounded caching would improve portfolio-scale throughput.
5. **Credit survival uses numerical quadrature in `CIRHazardRateModel.survival_probability`.** Clear and simple, but avoid in tight loops; a closed-form/kernel path would be cheaper when used repeatedly.
6. **Greeks FD/AD cost scales with bump count and path count by design.** This is expected, but users need guidance/benchmarks for stable `n_paths`/step settings (Heston MC Greeks are intentionally unsupported in `greeks.py`).

## 5. Model Cutting-Edgedness (Practical Assessment)

### Modern / strong for a compact XVA library
- **Broad asset-class coverage:** IR (LGM 1F/2F, HW1F, Vasicek, CIR), Credit (CIR hazard), FX (Two-currency Gaussian, Garman-Kohlhagen, Heston with skew calibration), Inflation (Jarrow-Yildirim, Black inflation).
- **Measure-aware cross-asset modeling:** explicit quanto drifts in FX and inflation models are a practical, non-trivial feature.
- **Solid numerical methods:** QMC (Sobol/Halton/LHS) + caching, Numba kernels, numexpr/chunked XVA, LGM conditional-discount swaption quadrature, LSM Bermudan lower bound, Heston Little-Heston-Trap conditional pricing/control variate, dual-number AD (including Hessians/cross-gammas).
- **XVA scope is broad for code size:** CVA/DVA/FCA/FBA/FVA/KVA/MVA/COLVA, CSA netting, MTA, segregated IM treatment, portfolio-level aggregation.

### Solid but not frontier (relative to current market practice)
- **IR dynamics remain short-rate/LGM-centric:** no LMM/SABR-LMM, no general HJM/Cheyette implementation, no stochastic basis/tenor-basis modeling, no explicit multi-curve discount/forecast separation in trade valuation.
- **Credit is intensity-only CIR:** no structural/jump-diffusion default models, no portfolio credit copulas, and no explicit wrong-way/right-way risk coupling hooks beyond exposure-credit separation.
- **Volatility/smile coverage is limited:** Heston for FX and Black/lognormal inflation; no local-stochastic vol, no SABR for rates/inflation smiles, no joint stochastic-rates + stochastic-vol calibration framework beyond current composition.
- **XVA methodology is practitioner-classic rather than frontier:** no SIMM/CCR capital dynamics, no dynamic IM model beyond PFE-scaling proxy, no dynamic collateral/rehypothecation schedules beyond scalar rates/flags, no WWR/RWR copulas, no hedge/replication XVA or capital projection dynamics.
- **Acceleration architecture is not fully backend-native:** `TensorBackend` abstraction exists (`src/xvasim/backend.py`), but core simulation/pricing/XVA paths are primarily NumPy/Numba/Python loops rather than backend-dispatched tensor execution.

## 6. Actionable Recommendations (No Code Changes)

1. **Tighten correctness observability in pricing fallbacks.** Replace broad `except Exception` benchmark-enrichment catches in `src/xvasim/pricing_engine.py` (FX option/digital analytical benchmark paths) with narrower exceptions and/or explicit diagnostic fields so failures are visible without breaking MC pricing outputs.
2. **Add targeted tests for uncovered/risky branches.** Prioritize `src/xvasim/jit.py` (Numba-disabled/import fallback parity), `src/xvasim/cva_engine.py`/`src/xvasim/portfolio.py` (segregated IM + CSA + no-IR/no-FX/shape branches), generic non-LGM legs in `TwoCurrencyFXModel`/`JarrowYildirimModel` (quanto-drift sanity and stepping consistency), and `src/xvasim/greeks.py` unsupported-model/error paths.
3. **Lock portfolio market-simulation shape contracts.** Ensure discount-factor outputs are consistently 2D `(n_paths, n_dates)` across all `simulate_market`/`compute_portfolio_xva` branches (including deterministic/no-IR fallback) and add a regression test.
4. **Run an evidence-driven performance pass.** Profile `compute_portfolio_xva`, `HestonFXModel.conditional_option_price`, and generic FX/JY IR-leg stepping; prioritize removing nested per-step `simulate_paths` calls and Python-level per-path Fourier loops.
5. **Document semantic boundaries more explicitly.** Clarify "model-native" vs "curve-consistent" discounting for Vasicek/CIR/HW1F, surface the documented LGM curve-reproduction bias as a user-facing pricing note, and keep the Heston-MC-Greeks limitation explicit.
6. **Workspace hygiene before feature work.** Separate or commit the pre-existing dirty/untracked files, then re-run the full quality gates on a clean delta to keep auditability high.

## 7. Bottom Line

The codebase is in a healthy, test-strong state (all observed gates green, 97.1% coverage) with solid mathematical implementations for its declared scope. The main risks are not failing tests but **silent fallback/shape/semantic edge cases** (broad exception catches, generic non-LGM composition paths, some branchy portfolio/Greeks areas) and **performance ceilings** in Python-loop-heavy simulation/valuation paths. The model/XVA feature set is strong for a compact library, while "frontier" production features (multi-curve/LMM-SABR/stochastic-local vol, SIMM/dynamic IM & WWR/RWR, backend-native acceleration) remain future extensions.