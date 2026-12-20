# XvaSim Project Tracker

Concise status ledger for `XvaSim`. Update when work lands and verified quality gates pass.

## Snapshot

| Item | Value |
| :--- | :--- |
| Version | `0.1.0` (`pyproject.toml`, Python `>= 3.14`) |
| Tests | 555 passing (`pytest` & `unittest`) |
| Coverage | 98.7% (branch enabled; floor `95.0%`) |
| Ruff / Pyrefly | Clean (0 errors) |
| Last Verified | 2026-12-20 |

## Capabilities

| Area | Status | Summary |
| :--- | :--- | :--- |
| Foundation & Engine | `[x]` | Hatchling/`uv` packaging, `TensorBackend` (NumPy/PyTorch/CuPy/JAX), Numba `@njit` kernels + Python fallback, QMC (`Sobol`/`Halton`/`LHS`) with LRU cache & stateful generator. |
| Stochastic Models | `[x]` | `ModelRegistry` + `create_*_model` factories; IR (`LGM`, `TwoFactorLGM`, `HW1F`, `Vasicek`, `CIR`), Credit (`CIR`), FX (`TwoCurrency`, `GarmanKohlhagen`, `Heston`), Inflation (`JarrowYildirim`, `Black`). |
| Pricing & Calibration | `[x]` | 14 MC `price_*` / `benchmark_price_*` pairs (IRS, FRA, European & Bermudan swaptions, Cap/Floor, STIR future, CDS, XCCY, FX fwd/opt/digital, ZCIS, YoY, CPI option); IR swaption & FX RR/BF (Malz/Heston) calibration. |
| CVA / XVA Engine | `[x]` | CIR credit calibration, exposure profiling (`EE`/`EPE`/`ENE`/`Max PFE`/quantiles), chunked/`numexpr` `CVA`, `DVA`, `FVA` (`FCA`+`FBA`), `KVA`, `MVA`, `COLVA` (`funding`+`remuneration`), `compute_total_xva`. |
| Portfolio & CSA | `[x]` | `@runtime_checkable` `Trade` protocol + 8 FX/IR/Inflation trades, `MarketSimulation` (`simulate_market`), `Portfolio` netting, `CSA` (thresholds, MTA, IA, `reinvestment_rate_ann`, `im_segregated`), Heston conditional valuation, `compute_portfolio_xva`. |
| Autodiff Greeks | `[x]` | Forward-mode `Dual`/`Dual2` full symmetric Hessian (`compute_greeks`) across FX, IR, and Inflation trades; exact LGM swaption boundary-movement Hessians & pathwise QMC MC. |
| Benchmarks & Hygiene | `[x]` | Unit, integration, MC-vs-analytical, AD-vs-FD, and external literature/ORE/QuantLib benchmarks (`tests/external_benchmarks/`); legacy shims removed. |

## Recent Milestones

| Date | Commit | Milestone |
| :--- | :--- | :--- |
| 2026-09-08 | `6d1e59a`, `837fc1e` | Pyrefly strictness cleanup, repo hygiene (`.gitignore`, untracked `.pyc`/`.coverage`), canonical `*Params` normalization. |
| 2026-09-12 | — | Full XVA suite (`DVA`/`FVA`/`KVA`/`MVA`), `Portfolio` layer, forward-mode AD `Greeks`, YoY convexity benchmark, FRA/Swaption/CDS/Cap-Floor/STIR/FX-Digital pricers. |
| 2026-10-31 | `0bf692e`, `0e15ec0` | `CSA` collateral + `COLVA`, Bermudan LGM backward induction + cross-fitted LSM, kink-aware European swaption quadrature, FX RR/BF & Malz/Heston smile calibration. |
| 2026-11-01 | `fbdab78`, `4e1ac57` | Extended `CSA` (`reinvestment_rate_ann`, `im_segregated`); `TwoFactorLGM` (`G2++` equal-$\kappa$ model). |
| 2026-11-27 | `7f2428d` | Full-Hessian `Dual2` & multi-asset AD Greeks across FX, IR, and Inflation trades. |
| 2026-12-20 | `2814e9a` | Multi-asset IR + Inflation `Portfolio`/`MarketSimulation`; `HestonFXModel.conditional_option_price` in `Portfolio`; `tests/external_benchmarks/` (Andersen 2008, Reiswich & Wystup 2010, Brigo & Mercurio / QuantLib, Jarrow-Yildirim 2003, ORE Examples 10/13). |
| 2026-12-20 | — | Modularized `pricing_engine.py` into `src/xvasim/pricing/` subpackage (`common`, `calibration`, `fx`, `inflation`, `ir`, `bermudan`, `credit`, `cross_currency`); tightened FX/inflation fallbacks and expanded fallback/boundary test coverage (98.7%). |

## Active Focus

- Address remaining Pyrefly warning debt (`0 errors`, suppressed/warning cleanup) and Heston calibration/Fourier performance profiling.

## Related Docs

- [`AGENTS.md`](../AGENTS.md) — Rules, quality gates, model contracts, and invariants.
- [`README.md`](../README.md) — API reference, mathematical spec, and examples.
- [`FIXES_AND_COVERAGE.md`](FIXES_AND_COVERAGE.md) — Known behavior notes, changelog, and coverage breakdown.
