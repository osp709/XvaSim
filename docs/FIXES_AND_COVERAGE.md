# XvaSim Fixes & Test Coverage

## Known & Intended Behavior Notes

- **LGM bank-account vs. curve reproduction.** Direct Monte Carlo of LGM `discount_path` yields $\mathbb{E}^{\mathbb{Q}}[D(0,T)] = P(0,T)(1 + \varepsilon(T))$ with $\varepsilon \approx +5\times 10^{-6}$ at $T=1$, $+1.2\times 10^{-4}$ at $T=3$, $+7\times 10^{-4}$ at $T=5$ ($\sigma=0.8\%$, $\kappa=3\%$). This is an intended property of LGM's `short_rate`/`zeta` drift convention, not a quadrature bug: `_lgm_state_moments` matches simulated means to $t \approx 0$. Consequences: (a) payer-receiver parity in `benchmark_price_swaption` holds to ~`1e-4` relative (MC shares the same bias, so benchmark-vs-MC comparisons remain valid); (b) parity tests use an absolute tolerance rather than a tight relative one.
- **Model-native vs. curve-consistent IR discounting.** `LGMModel`, `TwoFactorLGM`, and `HullWhite1FModel` calibrate their drift/shift to match the input discount curve (`HullWhite1FModel.discount_path` integrates simulated short rates trapezoidally while `zero_coupon_bond` is curve-anchored). By contrast, `VasicekModel` and `CIRInterestRateModel` are *model-native*: their `simulate_paths`, `discount_path`, and `zero_coupon_bond` evolve solely from `(kappa_ann, theta_ann, sigma_ann, r0_ann)` without a time-dependent curve-restoring shift (supplied `discount_curve_yrs`/`discount_factors` are used only by `interpolate_discount_factor`).
- **Heston Monte Carlo Greeks.** `compute_greeks(..., method="analytical")` supports `HestonFXModel` via semi-analytical forward AD, whereas `compute_greeks(..., method="monte_carlo")` intentionally raises `NotImplementedError` for Heston (pathwise MC Greeks support terminal-GBM `GarmanKohlhagenFXModel` only).
- **XVA time-grid contract.** `compute_cva` and `compute_total_xva` interpret `times` as an exposure grid where intervals are `np.diff(times)` and `t=0` carries zero default-interval contribution (`marginal_pds` align to `times[1:]`).

---

## Changelog

| Date | Commit | Change | Scope | Verification |
| :--- | :--- | :--- | :--- | :--- |
| 2026-09-08 | `6d1e59a` | Removed redundant `float(...)` casts; updated `use_backend` annotation to `typing.Generator`. | Core & models | 192 tests, 97.6% cov |
| 2026-09-08 | `837fc1e` | Untracked `*.pyc` / `.coverage`; expanded `.gitignore`. | Repo | `git ls-files` clean |
| 2026-09-09 | — | Normalized canonical `*Params` / API names; removed `FXLGMParams` and legacy test aliases. | `models/`, `cva_engine.py`, `pricing_engine.py`, `tests/` | 223 tests, 98.0% cov |
| 2026-09-09 | — | Added `compute_dva`/`fva` (`fca`+`fba`)/`kva`/`mva`/`total_xva` and ENE/FE profile keys. | `cva_engine.py`, `__init__.py` | 223 tests, 98.0% cov |
| 2026-09-11 | — | Added `portfolio.py` (`Trade`, `FXForwardTrade`, `FXEuropeanOptionTrade`, `Portfolio`, `compute_portfolio_xva`) and `greeks.py` (`Dual`/`Dual2`, `compute_greeks`). | `portfolio.py`, `greeks.py`, `models/fx/` | 305 tests, 97.1% cov |
| 2026-09-12 | — | Added YoY JY convexity benchmark, FRA, European swaption, CDS, Cap/Floor, STIR future, and FX digital pricers; fixed 1D Gauss-Hermite normalization (`√π`) and Heston digital `TypeError` guard. | `pricing_engine.py`, `__init__.py`, `tests/unit/pricing/` | 396 tests, 97.2% cov |
| 2026-10-17 | `0bf692e` | Added `CSA`, `compute_collateral_balance`, and `compute_colva` (`funding`/`remuneration` legs). | `cva_engine.py`, `portfolio.py` | 417 tests, 97.2% cov |
| 2026-10-31 | `0e15ec0` | Added Bermudan swaption (rolling $T$-forward backward induction + cross-fitted LSM); fixed European swaption ~1.1% bias using kink-aware split Gauss-Legendre; added FX RR/BF + Malz + Heston calibration. | `pricing_engine.py`, `models/fx/heston.py`, `models/base.py` | 469 tests, 97.3% cov |
| 2026-11-01 | `fbdab78` | Extended `CSA` with `reinvestment_rate_ann` (rehypothecation) and `im_segregated` (segregated IM). | `portfolio.py`, `cva_engine.py` | 474 tests, 97.3% cov |
| 2026-11-01 | `4e1ac57` | Added `TwoFactorLGM` / `TwoFactorLGMParams` (`two_factor_lgm`, `two_factor_gaussian`). | `models/ir/two_factor_lgm.py` | 483 tests, 97.3% cov |
| 2026-11-27 | `7f2428d` | Upgraded `Dual2` to full symmetric Hessians and extended `compute_greeks` to IR and Inflation trades. | `greeks.py`, `__init__.py` | 499 tests, 97.3% cov |
| 2026-12-20 | `2814e9a` | Expanded `portfolio.py` to IR & Inflation trades + `HestonFXModel.conditional_option_price`; added `tests/external_benchmarks/` (14 tests, 18 subtests). | `portfolio.py`, `greeks.py`, `models/fx/heston.py`, `tests/external_benchmarks/` | 547 tests, 97.6% cov |
| 2026-12-20 | — | Split `pricing_engine.py` into `src/xvasim/pricing/` subpackage (`common`, `calibration`, `fx`, `inflation`, `ir`, `bermudan`, `credit`, `cross_currency`), removed unreachable FX unit-discount fallbacks, fixed JY zero-variance CPI guard, and added modularization/`NUMBA_DISABLE_JIT`/fallback regression tests. | `src/xvasim/pricing/`, `tests/`, `docs/` | 555 tests, 98.7% cov |

---

## Test Coverage

**Snapshot (2026-12-20):** `555` tests passing (`pytest` & `unittest`), `6,265` statements (`6,210` covered, `55` missing), `1,494` branches (`43` partial), **98.7% total coverage** (floor: `95.0%`).

```bash
uv run coverage run -m pytest tests/
uv run coverage report -m
```

| Module | Coverage | Notes (Missing Lines / Branches) |
| :--- | :--- | :--- |
| `xvasim/__init__.py` | 100.0% | — |
| `xvasim/backend.py` | 98.4% | 392, 534; branches `502->505`, `822->exit` |
| `xvasim/cva_engine.py` | 99.0% | 387, 1043 |
| `xvasim/greeks.py` | 97.7% | Operator/AD guard branches |
| `xvasim/jit.py` | 98.7% | Pure-Python fallback (123-124) |
| `xvasim/models/__init__.py` | 100.0% | — |
| `xvasim/models/base.py` | 100.0% | — |
| `xvasim/models/registry.py` | 100.0% | — |
| `xvasim/models/credit/__init__.py` | 100.0% | — |
| `xvasim/models/credit/cir.py` | 100.0% | — |
| `xvasim/models/fx/__init__.py` | 100.0% | — |
| `xvasim/models/fx/garman_kohlhagen.py` | 100.0% | — |
| `xvasim/models/fx/heston.py` | 98.2% | 413, 436-442, 497-498, 714, 721 |
| `xvasim/models/fx/two_currency.py` | 100.0% | — |
| `xvasim/models/inflation/__init__.py` | 100.0% | — |
| `xvasim/models/inflation/black_inflation.py` | 98.0% | 88-93 |
| `xvasim/models/inflation/jarrow_yildirim.py` | 98.2% | 135, 140 |
| `xvasim/models/ir/` (`__init__`, `cir`, `hull_white`, `two_factor_lgm`, `vasicek`) | 100.0% | — |
| `xvasim/models/ir/lgm.py` | 98.5% | 430-431 |
| `xvasim/portfolio.py` | 98.2% | Validation/fallback branches |
| `xvasim/pricing/__init__.py` | 100.0% | — |
| `xvasim/pricing/bermudan.py` | 99.0% | 220->222, 321 |
| `xvasim/pricing/calibration.py` | 100.0% | — |
| `xvasim/pricing/common.py` | 99.1% | 411 |
| `xvasim/pricing/credit.py` | 100.0% | — |
| `xvasim/pricing/cross_currency.py` | 100.0% | — |
| `xvasim/pricing/fx.py` | 100.0% | — |
| `xvasim/pricing/inflation.py` | 100.0% | — |
| `xvasim/pricing/ir.py` | 99.5% | 1323, 1333->1335 |
| `xvasim/qmc.py` | 99.0% | Branch `585->588`, 622 |
| `xvasim/utils.py` | 100.0% | — |
| **TOTAL** | **98.7%** | **55 statements, 43 branches** |
