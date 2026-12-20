# AGENTS.md

Authoritative specification for `XvaSim` agentic rules, architecture, and development standards. If any other document disagrees with this file, this file wins.

## Identity & Module Map

`XvaSim` is a Python `>= 3.14` library (package `xvasim`, Hatchling build backend, `src/` layout) for simulating/calculating valuation adjustments (XVAs) and pricing multi-asset derivatives across Interest Rates, FX, Credit, and Inflation.

| Path | Responsibility |
| :--- | :--- |
| [`src/xvasim/__init__.py`](src/xvasim/__init__.py) | Public root exports (alphabetically sorted `__all__`). |
| [`src/xvasim/backend.py`](src/xvasim/backend.py) | `TensorBackend` abstraction (`NumPyBackend`, `PyTorchBackend`, `CuPyBackend`, `JAXBackend`), `get_backend`/`set_backend`/`use_backend`. |
| [`src/xvasim/jit.py`](src/xvasim/jit.py) | Numba `@njit(fastmath=True, nogil=True)` kernels with pure-Python fallback (`NUMBA_DISABLE_JIT=1`), `simulate_model_paths_kernel`. |
| [`src/xvasim/qmc.py`](src/xvasim/qmc.py) | Sobol/Halton/LHS/PRNG variates (`RandomSequenceType`), `QMCSequenceCache`, `QMCSequenceGenerator`, `compare_t0_npv_fitting`. |
| [`src/xvasim/utils.py`](src/xvasim/utils.py) | ACT/365.25 date-to-year conversion (`dates_to_years`). |
| [`src/xvasim/models/base.py`](src/xvasim/models/base.py) | `RiskFactorType` enum and ABCs (`StochasticModel`, `InterestRateModel`, `CreditModel`, `FXModel`, `InflationModel`). |
| [`src/xvasim/models/registry.py`](src/xvasim/models/registry.py) | `ModelRegistry`, `create_ir_model`, `create_credit_model`, `create_fx_model`, `create_inflation_model`, `list_available_models`. |
| [`src/xvasim/models/ir/`](src/xvasim/models/ir/) | `lgm.py`, `two_factor_lgm.py`, `hull_white.py`, `vasicek.py`, `cir.py`. |
| [`src/xvasim/models/credit/`](src/xvasim/models/credit/) | `cir.py` (`CIRHazardRateModel`). |
| [`src/xvasim/models/fx/`](src/xvasim/models/fx/) | `two_currency.py`, `garman_kohlhagen.py`, `heston.py` (incl. `convert_rr_bf_to_strikes_and_vols`, `malz_delta_smile`). |
| [`src/xvasim/models/inflation/`](src/xvasim/models/inflation/) | `jarrow_yildirim.py`, `black_inflation.py`. |
| [`src/xvasim/pricing/`](src/xvasim/pricing/) | Modular pricing subpackage (`common.py`, `calibration.py`, `fx.py`, `inflation.py`, `ir.py`, `bermudan.py`, `credit.py`, `cross_currency.py`) for MC pricers (`price_*`), analytical benchmarks (`benchmark_price_*`), `PricingResult`, and IR/FX calibration. |
| [`src/xvasim/cva_engine.py`](src/xvasim/cva_engine.py) | CIR credit calibration, exposure profiling, chunked/numexpr CVA/DVA/FVA(FCA+FBA)/KVA/MVA/COLVA, `compute_total_xva`. |
| [`src/xvasim/portfolio.py`](src/xvasim/portfolio.py) | `Trade` protocol + 8 concrete trades, `MarketSimulation`, `simulate_market`, `CSA`, `Portfolio`, `compute_portfolio_xva`. |
| [`src/xvasim/greeks.py`](src/xvasim/greeks.py) | Forward-mode AD (`Dual`/`Dual2` full Hessian), `compute_greeks`, `GreeksResult`. |
| [`tests/`](tests/) | `unit/`, `integration/`, `benchmarks/`, `external_benchmarks/`, `helpers/`, `conftest.py` (dual `pytest` + `unittest`). |
| [`examples/`](examples/) | Standalone reference scripts (`portfolio_cva_simulation.py`). |

## Hard Rules

- **Tooling**: Use `uv` exclusively for dependencies, environments, and commands — never `pip`, `poetry`, or `conda`.
- **Core vs. Optional Deps**: Core dependencies are `hatchling`, `numba`, `numexpr`, `numpy`, `scipy` (`pyproject.toml`). Never import `torch`, `cupy`, or `jax` unconditionally at package load time; GPU acceleration goes through `TensorBackend` only.
- **No Legacy Preservation**: Never preserve or reintroduce deprecated shims, aliases, or parameter dataclasses (e.g. `FXLGMParams`). Canonical `*Params` dataclasses are first-class API. When changing an interface, update all callers, exports, tests, and docs in the same change.
- **Test Discipline**: Every feature or fix must add/update tests in the same change and pass under both `pytest` and `unittest`. Use pytest markers (`unit`, `integration`, `benchmark`, `slow`). Extend `tests/benchmarks/` and `tests/external_benchmarks/` when adding pricers, models, or XVA mechanics.
- **Docs Sync**: Keep `README.md`, `AGENTS.md`, `docs/PROJECT_TRACKER.md`, and `docs/FIXES_AND_COVERAGE.md` aligned with code; do not introduce extra split AI-guide documents.

## Naming, Lint & Typing Conventions

- **Units suffixes** (strictly enforced across public APIs):
  - Times & tenors: `_yrs` (e.g. `maturity_yrs`, `tenors_yrs`, `pay_freq_yrs`; 6 months = `0.5`).
  - Rates, vols & spreads: `_ann` (e.g. `kappa_ann`, `sigma_ann`, `fx_vol_ann`, `cpi_vol_ann`; 2.5% = `0.025`).
- **Ruff** (`pyproject.toml`): line length `88`, target `py314`, rules `E, W, F, I, N, UP, B, C4, RUF`. Function-local variables must be lowercase (`N806`). `__all__` must be alphabetically sorted in every `__init__.py`.
- **Pyrefly**: Python `3.14.0` (`uv run pyrefly check`). Annotate every parameter and return type; use `@typing.overload` for polymorphic interfaces; avoid redundant `float(...)` on statically typed `float`; convert NumPy arrays explicitly via `np.asarray(..., dtype=np.float64)`; annotate `@contextlib.contextmanager` functions as `typing.Generator[YieldType]` (not `Iterator` or 3-arg `Generator`).

## Quality Gates

A task is complete only when all checks pass on the final code state without suppressed warnings:

```bash
uv run ruff check .
uv run pyrefly check
uv run pytest tests/
uv run python -m unittest discover tests
uv run coverage run -m pytest tests/
uv run coverage report -m        # fail_under = 95.0%
```

## Model Registry & Simulation Contracts

All models register via `@ModelRegistry.register("<risk_factor_type>", "<key>")` and construct via `create_*_model` factories or directly.

| Risk Factor | Concrete Class | Registry Keys | Params Dataclass |
| :--- | :--- | :--- | :--- |
| `interest_rate` | `LGMModel` | `lgm`, `linear_gauss_markov` | `LGMParams` |
| `interest_rate` | `TwoFactorLGM` | `two_factor_lgm`, `two_factor_gaussian` | `TwoFactorLGMParams` |
| `interest_rate` | `HullWhite1FModel` | `hull_white`, `hull_white_1f`, `hw1f` | `HullWhite1FParams` |
| `interest_rate` | `VasicekModel` | `vasicek` | `VasicekParams` |
| `interest_rate` | `CIRInterestRateModel` | `cir`, `cir_ir`, `cox_ingersoll_ross` | `CIRInterestRateParams` |
| `credit` | `CIRHazardRateModel` | `cir`, `cir_hazard_rate`, `cox_ingersoll_ross` | `CIRHazardRateParams` |
| `fx` | `TwoCurrencyFXModel` | `two_currency`, `cross_currency` | `TwoCurrencyFXParams` |
| `fx` | `GarmanKohlhagenFXModel` | `garman_kohlhagen`, `black_scholes`, `gbm` | `GarmanKohlhagenFXParams` |
| `fx` | `HestonFXModel` | `heston`, `heston_fx` | `HestonFXParams` |
| `inflation` | `JarrowYildirimModel` | `jarrow_yildirim`, `jy`, `two_factor_hw` | `JarrowYildirimParams` |
| `inflation` | `BlackInflationModel` | `black`, `black_inflation`, `lognormal` | `BlackInflationParams` |

**`simulate_paths` return contracts:**
- IR: `(n_paths, n_steps + 1)` state array.
- FX: `(times, x_dom, x_for, fx_spot)` — for Heston: `(times, v_paths, x_dummy, fx_spot)`.
- Inflation: `InflationSimulationResult` supporting 4-tuple unpacking `(times, x_nom, x_real, cpi)`.

**Checklist to add a model or risk factor:**
1. Subclass the domain ABC in `src/xvasim/models/<category>/<model>.py` (or add a `RiskFactorType` + ABC in `base.py`).
2. Register with `@ModelRegistry.register(...)`.
3. Re-export from subpackage `__init__.py`, `models/__init__.py`, and `xvasim/__init__.py` (keep `__all__` sorted).
4. Add unit tests (`tests/unit/models/...`), integration tests if coupled, and convergence benchmarks (`tests/benchmarks/`).

## Architectural & Mathematical Invariants

Do not regress these model-agnostic design patterns and numerical contracts:

- **Generic Dispatchers & Composition**:
  - `calibrate_ir_model_to_swaptions(..., model_type=...)` and `InterestRateModel.swaption_price_normal`.
  - `_calibrate_credit_model` / `_credit_model_survival_probability` and `CreditModel.calibrate_from_spreads`.
  - `calibrate_fx_model_to_rr_bf` / `FXModel.calibrate_to_rr_bf` (`convert_rr_bf_to_strikes_and_vols`, `malz_delta_smile`).
  - `TwoCurrencyFXModel.from_ir_models` and `JarrowYildirimModel.from_ir_models` (quanto-adjusted foreign/real drift under domestic/nominal measure).
  - `simulate_model_paths_kernel(model_type, ...)` + pure-numeric Numba credit calibration kernels (avoid per-iteration dataclass allocation).
- **`PricingResult`**: `dict[str, Any]` subclass with dual attribute/dict access (`res.price` / `res["price"]`). Primary `price_*` pricers run Monte Carlo by default and report `analytical_benchmark_price`; LGM pricers (swaption, Bermudan, cap/floor, STIR future) and analytical-capable pricers support `n_paths=None` where documented.
- **LGM Conditioning & Curve-Reproduction Note**:
  - Under LGM, $(x(T), I(T))$ with $I(T)=\int_0^T e^{-\kappa s}x(s)\,ds$ is bivariate Gaussian and $D(0,T)=P(0,T)\exp(-I-\psi_2/2)$, giving conditional discount $\mathbb{E}^{\mathbb{Q}}[D(0,T)\mid x]=P(0,T)\exp(-\text{slope}\cdot x+\tfrac12\text{cond}-\tfrac12\psi_2)$.
  - Note: $\mathbb{E}^{\mathbb{Q}}[D(0,T)]\ne P(0,T)$ (~`5e-6` at `T=1`, `7e-4` at `T=5`) is an intended property of LGM's `short_rate`/`zeta` convention, not a quadrature bug (documented in `docs/FIXES_AND_COVERAGE.md`).
  - `benchmark_price_swaption` integrates the conditional-discount integrand via 90-node Gauss-Legendre panels split at the exercise-boundary kink (`_first_sign_change`), never global Gauss-Hermite across the kink.
  - `benchmark_price_bermudan_swaption` runs exact state-space backward induction on the rolling $T$-forward state (80-node Gauss-Hermite continuation on a cubic-spline grid, returning `exercise_boundary_state`). Single-exercise Bermudan matches European `benchmark_price_swaption` to ~`1e-10`.
  - `price_bermudan_swaption` uses cross-fitted Longstaff-Schwartz LSM (`[1, s, s^2, x, x^2]`) on path halves for an unbiased out-of-sample lower bound (`n_paths=None` returns exact LGM or raises `ValueError` for non-LGM).
- **Two-Factor LGM**: Shares $\kappa_{\text{ann}}$ across two independent factors; combined state $x=x_1+x_2$, $\zeta=\zeta_1+\zeta_2$ ($\sigma_{\text{eff}}=\sqrt{\sigma_1^2+\sigma_2^2}$), inheriting all LGM analytic pricers.
- **Heston Conditional Valuation**: `HestonFXModel.conditional_option_price` evaluates path-wise options for `Portfolio` via Lewis (2001) Little Heston Trap Fourier quadrature with a Black-Scholes control variate (collapsing to Black-76 with integrated variance when $\sigma_v < 10^{-6}$).
- **CSA & XVA**: `CSA` models bilateral thresholds, MTA dead-band, independent amount, collateral reinvestment (`reinvestment_rate_ann`, superseding remuneration rate in COLVA), and segregated IM (`im_segregated`, excluding IM from CSA collateral netting so it is priced via MVA). `compute_fva` decomposes into symmetric `fca` + `fba`; `compute_colva` decomposes into `colva_funding` + `colva_remuneration`. Use `compute_cva(..., chunk_size=..., use_numexpr=True)` / `compute_cva_chunked` for large path counts.
- **Portfolio & Greeks**: `Trade` is `@typing.runtime_checkable` across 8 trades (FX, IR, Inflation); `Dual2` propagates full symmetric Hessians (diagonal + cross-gammas) including implicit boundary-movement derivatives for LGM swaptions.
- **QMC Caching**: Expose `random_type`, `seed`, `scramble`, `use_cache`; use `QMCSequenceCache` / `QMCSequenceGenerator` for bump-and-reval runs.

## Commit Etiquette

- Only commit when explicitly asked.
- Never commit `*.pyc`, `__pycache__/`, `.coverage*`, `.pytest_cache/`, `.ruff_cache/`, or `.venv/`.
- Write concise, imperative commit messages matching repository history.
