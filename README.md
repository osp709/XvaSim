<p align="center">
  <img src="assets/logo.png" alt="XvaSim Logo" width="150" />
</p>

# XvaSim: Valuation Adjustment (XVA) Simulation & Calculation Engine

[![Python](https://img.shields.io/badge/Python-3.14%2B-blue.svg)](pyproject.toml)
[![Build Backend](https://img.shields.io/badge/Build-Hatchling-orange.svg)](pyproject.toml)
[![Package Manager](https://img.shields.io/badge/Package-uv-green.svg)](https://github.com/astral-sh/uv)
[![Tests](https://img.shields.io/badge/Tests-499%20Passed-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/Coverage-97.3%25-brightgreen.svg)](docs/FIXES_AND_COVERAGE.md)
[![Lint](https://img.shields.io/badge/Ruff-Clean-blueviolet.svg)](pyproject.toml)
[![Typing](https://img.shields.io/badge/Pyrefly-0%20Errors-success.svg)](pyproject.toml)

`XvaSim` is a high-performance Python library designed for simulating and calculating credit and valuation adjustments (XVAs) and pricing multi-asset derivatives across Interest Rates, Foreign Exchange (FX), Credit, and Inflation risk factors.

---

## 📌 Project Status Snapshot

| Dimension | Current Specification | Verification / Source |
| :--- | :--- | :--- |
| **Package Version** | `0.1.0` | [`pyproject.toml`](pyproject.toml#L3) |
| **Python Target** | `>= 3.14` | [`pyproject.toml`](pyproject.toml#L13) |
| **Test Suite** | **499 passed** (Pytest & Unittest dual-runner compatible) | [`tests/`](tests/) |
| **Test Coverage** | **97.3%** (strict quality gate floor: `>= 95.0%`) | [`docs/FIXES_AND_COVERAGE.md`](docs/FIXES_AND_COVERAGE.md) |
| **Static Typing** | Clean (**0 errors**, Python 3.14 strict mode) | [`uv run pyrefly check`](pyproject.toml#L111) |
| **Code Style & Linting** | Clean (Ruff rules `E`, `W`, `F`, `I`, `N`, `UP`, `B`, `C4`, `RUF`) | [`uv run ruff check .`](pyproject.toml#L88) |
| **Core Dependencies** | `numpy`, `scipy`, `numexpr`, `numba`, `hatchling` | [`pyproject.toml`](pyproject.toml#L15-L21) |
| **Hardware Backends** | NumPy (CPU default), PyTorch (CPU/CUDA/MPS), CuPy (CUDA GPU), JAX (CPU/GPU/TPU) | [`src/xvasim/backend.py`](src/xvasim/backend.py#L52) |
| **Project Tracking** | Active status & milestone ledger | [`docs/PROJECT_TRACKER.md`](docs/PROJECT_TRACKER.md) |

---

## 🎯 Core Pricing Philosophy: Monte Carlo as Primary Pricer

> **Source:** [`src/xvasim/pricing_engine.py`](src/xvasim/pricing_engine.py) — [`PricingResult`](src/xvasim/pricing_engine.py#L169), [`price_interest_rate_swap`](src/xvasim/pricing_engine.py#L2050) (representative `price_*`), [`benchmark_price_interest_rate_swap`](src/xvasim/pricing_engine.py#L2009) (representative `benchmark_price_*`), and the LGM quadrature internals in [`_lgm_swaption_benchmark`](src/xvasim/pricing_engine.py#L2636).

> [!IMPORTANT]
> **Monte Carlo Simulation is the primary pricing engine across `XvaSim`.**
> All public pricing functions (`price_*`) execute stochastic path simulations by default, computing path-wise discounted cash flows, simulated present values, standard errors, and terminal distributions.
> 
> **Analytical closed-form solutions (`benchmark_price_*`) are provided strictly as mathematical benchmarks** to validate, test, and verify the accuracy and convergence of the Monte Carlo simulation engine.

Every primary pricer returns both the simulated Monte Carlo price (`"price"` and `"std_error"`) and the exact analytical benchmark (`"analytical_benchmark_price"`). For LGM-priced instruments (swaptions, Bermudan swaptions, caps/floors, STIR futures) passing `n_paths=None` short-circuits the simulation and returns the exact benchmark directly.

All pricers return a [`PricingResult`](src/xvasim/pricing_engine.py#L169) — a `dict[str, Any]` subclass with dual dict/attribute access (`res["price"]` and `res.price`), plus the `price`, `std_error` and `analytical_benchmark_price` convenience properties. Exchange-traded direction and payoff selectors are the [`OptionType`](src/xvasim/pricing_engine.py#L140) and [`SwapLegType`](src/xvasim/pricing_engine.py#L152) enums.

---

## 📊 Supported Securities & Simulated Risk Factors

> **Source:** [`src/xvasim/pricing_engine.py`](src/xvasim/pricing_engine.py) (all `price_*` / `benchmark_price_*` pricers), [`src/xvasim/cva_engine.py`](src/xvasim/cva_engine.py) (`compute_cva` and the XVA suite), [`src/xvasim/portfolio.py`](src/xvasim/portfolio.py) (netting-set layer), and [`src/xvasim/greeks.py`](src/xvasim/greeks.py) (`compute_greeks`).

The following table summarizes all financial instruments and valuation adjustments supported by `XvaSim`, including the primary Monte Carlo pricer, dedicated analytical benchmark function, and the underlying simulated risk factors:

| Security / Instrument | Asset Class / Category | Primary MC Pricer (`price_*`) | Analytical Benchmark (`benchmark_price_*`) | Simulated Risk Factors | Description & Payoff Structure |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vanilla Interest Rate Swap (IRS)** | Rates | [`price_interest_rate_swap`](src/xvasim/pricing_engine.py#L2050) | [`benchmark_price_interest_rate_swap`](src/xvasim/pricing_engine.py#L2009) | Domestic Interest Rate $r_d(t)$ | Single-currency fixed-for-floating interest rate swap. Pays fixed/floating coupons on preset schedule. Computes par swap rate & forward annuity (PV01). |
| **Forward Rate Agreement (FRA)** | Rates | [`price_forward_rate_agreement`](src/xvasim/pricing_engine.py#L2288) | [`benchmark_price_forward_rate_agreement`](src/xvasim/pricing_engine.py#L2247) | Domestic Interest Rate $r_d(t)$ | Single-period contract on $[T_1,T_2]$ exchanging fixed rate $K$ vs realised floating rate; analytical value $N\tau P(0,T_2)(F(0;T_1,T_2)-K)$. |
| **European Swaption** | Rates | [`price_swaption`](src/xvasim/pricing_engine.py#L2447) | [`benchmark_price_swaption`](src/xvasim/pricing_engine.py#L2398) (LGM, exact) | Domestic Interest Rate $r_d(t)$ | European cash-settled payer/receiver swaption on a vanilla swap; LGM benchmark conditions on the Gaussian state $x(T_0)$ and integrates the exact discount integrand $P(0,T_0)e^{-\text{slope}\,x+\text{cond}/2-\psi_2/2}\,(\pm V(T_0,x))^{+}$ with a kink-aware Gauss-Legendre split at the exercise boundary (reproduces the single-exercise Bermudan to ~1e-10), reporting forward swap rate, annuity and normal vol. |
| **Bermudan Swaption** | Rates | [`price_bermudan_swaption`](src/xvasim/pricing_engine.py#L3847) | [`benchmark_price_bermudan_swaption`](src/xvasim/pricing_engine.py#L3783) (LGM, exact) | Domestic Interest Rate $r_d(t)$ | Co-terminal payer/receiver swaption exercisable on a schedule of dates; exact LGM benchmark by local rolling $T$-forward-measure backward induction (Gaussian-smoother continuation + closed-form bonds) returning the optimal `exercise_boundary_state` per date; model-agnostic Longstaff-Schwartz LSM with cross-fitted out-of-sample valuation; `n_paths=None` returns the exact value. |
| **Interest Rate Cap / Floor** | Rates | [`price_cap_floor`](src/xvasim/pricing_engine.py#L2942) | [`benchmark_price_cap_floor`](src/xvasim/pricing_engine.py#L2857) (LGM, exact) | Domestic Interest Rate $r_d(t)$ | Portfolio of caplets/floorlets on the simple forward index $L(T_i)=(1/P(T_i,T_{i+1})-1)/\tau$, paying $N\tau(\omega(L-K))^{+}$ at $T_{i+1}$; LGM benchmark prices each caplet exactly by 2D Gauss-Hermite over $(x(T_i),I(T_{i+1}))$, `n_paths=None` returns the exact value. |
| **STIR Interest Rate Future** | Rates | [`price_stir_future`](src/xvasim/pricing_engine.py#L3222) | [`benchmark_price_stir_future`](src/xvasim/pricing_engine.py#L3149) (LGM, exact) | Domestic Interest Rate $r_d(t)$ | Short-term interest rate future quoting $100(1-E[L])$ on the $\tau$-year index $L=(1/P(T,T+\tau)-1)/\tau$ with no discounting (daily MTM); LGM benchmark evaluates $E[L]$ exactly by 1D Gauss-Hermite over $x(T)\sim\mathcal{N}(0,\zeta(T))$ and reports the convexity adjustment. |
| **Single-Name Credit Default Swap (CDS)** | Credit | [`price_credit_default_swap`](src/xvasim/pricing_engine.py#L4033) | [`benchmark_price_credit_default_swap`](src/xvasim/pricing_engine.py#L3973) | Credit Hazard Rate $\lambda(t)$ | Protection buyer receives LGD on default, monitored on the premium grid, in exchange for a running premium; supports par-spread extraction and discounting via an optional IR model. |
| **Cross-Currency Swap (XCCY)** | Rates / FX | [`price_cross_currency_swap`](src/xvasim/pricing_engine.py#L4236) | [`benchmark_price_cross_currency_swap`](src/xvasim/pricing_engine.py#L4170) | Domestic IR $r_d(t)$, Foreign IR $r_f(t)$, Spot FX $S(t)$ | Multi-currency swap supporting fixed-for-floating, fixed-for-fixed, and floating-for-floating basis swaps with optional principal notional exchanges. |
| **FX Forward** | FX | [`price_foreign_exchange_forward`](src/xvasim/pricing_engine.py#L651) | [`benchmark_price_foreign_exchange_forward`](src/xvasim/pricing_engine.py#L589) | Domestic IR $r_d(t)$, Foreign IR $r_f(t)$, Spot FX $S(t)$ | Forward exchange contract: $N \times (S(T) - K)$ priced under domestic risk-neutral measure with Covered Interest Parity (CIP) benchmark. |
| **European FX Option (Call / Put)** | FX | [`price_foreign_exchange_option`](src/xvasim/pricing_engine.py#L862) | [`benchmark_price_foreign_exchange_option`](src/xvasim/pricing_engine.py#L749) | Spot FX $S(t)$, Domestic IR $r_d(t)$, Foreign IR $r_f(t)$, FX Variance $v(t)$ (Heston) | Vanilla European option on FX spot: $N \times \max(\omega(S(T) - K), 0)$ benchmarked against Garman-Kohlhagen / Black-76 / Heston semi-analytical formulas. |
| **FX Digital Option (Cash / Asset)** | FX | [`price_digital_option`](src/xvasim/pricing_engine.py#L1130) | [`benchmark_price_digital_option`](src/xvasim/pricing_engine.py#L1002) | Spot FX $S(t)$, Domestic IR $r_d(t)$, Foreign IR $r_f(t)$ | Cash-or-nothing (pays fixed cash) and asset-or-nothing (pays $S(T)$) European FX digitals; Garman-Kohlhagen closed form using $\Phi(\omega d_2)$ / $\Phi(\omega d_1)$ with zero-vol intrinsic fallbacks (Heston benchmark unsupported). |
| **Zero-Coupon Inflation Swap (ZCIS)** | Inflation | [`price_zero_coupon_inflation_swap`](src/xvasim/pricing_engine.py#L1585) | [`benchmark_price_zero_coupon_inflation_swap`](src/xvasim/pricing_engine.py#L1311) | Nominal IR $r_n(t)$, Real IR $r_r(t)$, CPI Index $I(t)$ | Single-exchange swap at maturity: pays fixed compounded rate $(1+K)^T - 1$ vs floating realized inflation index return $I(T)/I(0) - 1$. |
| **Year-on-Year Inflation Swap (YoY)** | Inflation | [`price_year_on_year_inflation_swap`](src/xvasim/pricing_engine.py#L1667) | [`benchmark_price_year_on_year_inflation_swap`](src/xvasim/pricing_engine.py#L1471) | Nominal IR $r_n(t)$, Real IR $r_r(t)$, CPI Index $I(t)$ | Multi-period swap exchanging annual fixed rate $K$ for annual CPI growth $\frac{I(T_i)}{I(T_{i-1})} - 1$ on each reset date. Black forecast uses the drift-less forward-CPI return $F(0,T_i)/F(0,T_{i-1})$; Jarrow-Yildirim applies a closed-form real-rate variance / real-CPI covariance convexity adjustment. |
| **CPI Index Option (Caplet / Floorlet)** | Inflation | [`price_consumer_price_index_option`](src/xvasim/pricing_engine.py#L1871) | [`benchmark_price_consumer_price_index_option`](src/xvasim/pricing_engine.py#L1771) | Nominal IR $r_n(t)$, Real IR $r_r(t)$, CPI Index $I(t)$ | European option on inflation index: Caplet $N \times \max\left(\frac{I(T)}{I(0)} - (1+K)^T, 0\right)$ and Floorlet $N \times \max\left((1+K)^T - \frac{I(T)}{I(0)}, 0\right)$. |
| **Portfolio Credit Valuation Adjustment (CVA)** | Credit / Multi-Asset | [`compute_cva`](src/xvasim/cva_engine.py#L186) | Marginal PD via CIR zero-curve | Credit Hazard Rate $\lambda(t)$, Underlying Portfolio Exposure | Path-wise Monte Carlo integration of counterparty default risk across simulated market exposure paths, discount factors, and marginal default probabilities. |
| **XVA Suite (DVA/FVA/KVA/MVA/COLVA)** | Credit / Multi-Asset | [`compute_dva`](src/xvasim/cva_engine.py#L328), [`compute_fva`](src/xvasim/cva_engine.py#L409), [`compute_kva`](src/xvasim/cva_engine.py#L504), [`compute_mva`](src/xvasim/cva_engine.py#L578), [`compute_colva`](src/xvasim/cva_engine.py#L661), [`compute_total_xva`](src/xvasim/cva_engine.py#L759) | Marginal PD via CIR zero-curve | Credit Hazard Rate, Exposure, Collateral Balance, Discount Factors | Debt, funding, capital, initial-margin, and collateral valuation adjustments with a single-pass `compute_total_xva` aggregator covering both sides of the trade, the CCAR capital charge, and CSA collateral funding. |
| **Portfolio (FX netting set)** | Credit / Multi-Asset | [`compute_portfolio_exposure`](src/xvasim/portfolio.py#L673), [`simulate_portfolio_exposure`](src/xvasim/portfolio.py#L760), [`compute_portfolio_xva`](src/xvasim/portfolio.py#L816) | Marginal PD via CIR zero-curve | Spot FX $S(t)$, Domestic/foreign IR, Credit Hazard Rate, CSA Collateral | `Trade` protocol ([`FXForwardTrade`](src/xvasim/portfolio.py#L148), [`FXEuropeanOptionTrade`](src/xvasim/portfolio.py#L177)), [`MarketSimulation`](src/xvasim/portfolio.py#L223), [`CSA`](src/xvasim/portfolio.py#L394) collateral, netting-set [`Portfolio`](src/xvasim/portfolio.py#L457), conditional-valuation exposure, and the end-to-end collateralized portfolio XVA ledger with EE/EPE/PFE profile. |
| **Greeks & Sensitivities** | FX / Rates / Inflation | [`compute_greeks`](src/xvasim/greeks.py) | AD-vs-analytical Black-76 / FD benchmarks | Spot FX, FX/CPI/IR vol, Domestic/foreign/nominal/real IR | Dependency-free forward-mode AD ([`Dual`](src/xvasim/greeks.py)/[`Dual2`](src/xvasim/greeks.py)) computing first-order gradients (`delta`, `vega`, `rho*`, `sensitivities`) and full symmetric Hessians (`gamma`, `vanna`, `volga`, `convexity`, `hessian`, `cross_gamma`) across FX, IR (`ForwardRateAgreementTrade`, `InterestRateSwapTrade`, `SwaptionTrade`), and Inflation (`ZeroCouponInflationSwapTrade`, `YearOnYearInflationSwapTrade`, `CPIOptionTrade`). |

---

## 🎲 Supported Risk Factors & Stochastic Models

> **Source:** [`src/xvasim/models/registry.py`](src/xvasim/models/registry.py) — [`ModelRegistry`](src/xvasim/models/registry.py#L33), [`create_ir_model`](src/xvasim/models/registry.py#L175), [`create_credit_model`](src/xvasim/models/registry.py#L195), [`create_fx_model`](src/xvasim/models/registry.py#L215), [`create_inflation_model`](src/xvasim/models/registry.py#L235), [`list_available_models`](src/xvasim/models/registry.py#L255); abstract contracts in [`src/xvasim/models/base.py`](src/xvasim/models/base.py).

`XvaSim` features a modular dynamic registry ([`ModelRegistry`](src/xvasim/models/registry.py#L33)) and factories ([`create_ir_model`](src/xvasim/models/registry.py#L175), [`create_credit_model`](src/xvasim/models/registry.py#L195), [`create_fx_model`](src/xvasim/models/registry.py#L215), [`create_inflation_model`](src/xvasim/models/registry.py#L235)) allowing plug-and-play selection of stochastic models for each simulated risk factor. Query the live registry at runtime with [`list_available_models`](src/xvasim/models/registry.py#L255).

| Risk Factor | Stochastic Model | Concrete Class | Registry Keys | Key Parameters |
| :--- | :--- | :--- | :--- | :--- |
| **Interest Rate** | Linear Gauss-Markov (LGM) | [`LGMModel`](src/xvasim/models/ir/lgm.py#L57) | `lgm`, `linear_gauss_markov` | $\kappa_{\text{ann}}$, $\sigma(t)_{\text{ann}}$, Discount Curve |
| | Two-Factor Linear Gauss-Markov | [`TwoFactorLGM`](src/xvasim/models/ir/two_factor_lgm.py#L39) | `two_factor_lgm`, `two_factor_gaussian` | $\kappa_{\text{ann}}$, $\sigma_{\text{grid,yrs}}$, $\sigma_{\text{values,ann}}$ (2 factors), Discount Curve |
| | Hull-White 1-Factor (HW1F) | [`HullWhite1FModel`](src/xvasim/models/ir/hull_white.py#L53) | `hull_white`, `hull_white_1f`, `hw1f` | $a_{\text{ann}}$, $\sigma_{\text{ann}}$, Discount Curve |
| | Vasicek Short Rate | [`VasicekModel`](src/xvasim/models/ir/vasicek.py#L49) | `vasicek` | $\kappa_{\text{ann}}$, $\theta_{\text{ann}}$, $\sigma_{\text{ann}}$, $r_0$ |
| | Cox-Ingersoll-Ross (CIR) | [`CIRInterestRateModel`](src/xvasim/models/ir/cir.py#L51) | `cir`, `cir_ir`, `cox_ingersoll_ross` | $\kappa_{\text{ann}}$, $\theta_{\text{ann}}$, $\sigma_{\text{ann}}$, $r_0$ |
| **Foreign Exchange (FX Spot & Volatility)** | Two-Currency Multi-Factor FX | [`TwoCurrencyFXModel`](src/xvasim/models/fx/two_currency.py#L49) | `two_currency`, `cross_currency` | Domestic/foreign IR models, $S_0$, $\sigma_{\text{fx}}$, $3\times3$ correlation |
| | Garman-Kohlhagen / Black-Scholes | [`GarmanKohlhagenFXModel`](src/xvasim/models/fx/garman_kohlhagen.py#L54) | `garman_kohlhagen`, `black_scholes`, `gbm` | $S_0$, $\sigma_{\text{fx}}$, $r_d$, $r_f$ (or discount curves) |
| | Heston Stochastic Volatility FX | [`HestonFXModel`](src/xvasim/models/fx/heston.py#L60) | `heston`, `heston_fx` | $S_0$, $v_0$, $\kappa_v$, $\theta_v$, $\sigma_v$, $\rho_{S,v}$, $r_d$, $r_f$ |
| **Counterparty Credit / Hazard Rate** | Cox-Ingersoll-Ross (CIR) Hazard Rate | [`CIRHazardRateModel`](src/xvasim/models/credit/cir.py#L57) | `cir`, `cir_hazard_rate`, `cox_ingersoll_ross` | $\kappa_{\text{ann}}$, $\theta_{\text{ann}}$, $\sigma_{\text{ann}}$, $\lambda_0$ |
| **Inflation (CPI Index & Real Rates)** | Jarrow-Yildirim (JY) Two-Economy | [`JarrowYildirimModel`](src/xvasim/models/inflation/jarrow_yildirim.py#L102) | `jarrow_yildirim`, `jy`, `two_factor_hw` | Nominal & real IR models, $I_0$, $\sigma_I$, $3\times3$ correlation |
| | Black CPI Forward Log-Normal | [`BlackInflationModel`](src/xvasim/models/inflation/black_inflation.py#L50) | `black`, `black_inflation`, `lognormal` | Nominal curve, Real curve, $I_0$, $\sigma_{I,\text{ann}}$ |

[`RiskFactorType`](src/xvasim/models/base.py#L29) also enumerates `EQUITY` and `COMMODITY` risk-factor categories (reserved for future asset classes). The enum and the [`StochasticModel`](src/xvasim/models/base.py#L49), [`InterestRateModel`](src/xvasim/models/base.py#L70), [`CreditModel`](src/xvasim/models/base.py#L235), [`FXModel`](src/xvasim/models/base.py#L287) and [`InflationModel`](src/xvasim/models/base.py#L340) base classes live in [`src/xvasim/models/base.py`](src/xvasim/models/base.py).

---

## 🔍 Comprehensive Codebase Tour & Implementation Guide

This section provides an in-depth walkthrough of every module, subsystem, and algorithm in `XvaSim`, linking each concept directly to its implementation in the code.

### 1. Package Root & Entry Point: [`src/xvasim/__init__.py`](src/xvasim/__init__.py)

The package root exposes the unified public API of `XvaSim`. It imports and re-exports all essential classes, functions, and models, enforcing an alphabetically sorted [`__all__`](src/xvasim/__init__.py#L144-L269) list. Consumers can import any model, pricer, adjustment, or backend utility directly:

```python
from xvasim import (
    HullWhite1FModel,
    LGMModel,
    Portfolio,
    compute_cva,
    compute_portfolio_xva,
    compute_total_xva,
    price_interest_rate_swap,
)
```

### 2. Hardware Acceleration & Tensor Backend: [`src/xvasim/backend.py`](src/xvasim/backend.py)

`XvaSim` is engineered to run seamlessly across CPU and GPU hardware without forcing hard dependencies on heavy external frameworks.

- **Backend Enumeration**: [`BackendType`](src/xvasim/backend.py#L52) identifies supported backends: `NUMPY`, `TORCH`, `CUPY`, and `JAX`.
- **Abstract Specification**: [`TensorBackend`](src/xvasim/backend.py#L112) defines the hardware-agnostic tensor API covering array construction ([`array`](src/xvasim/backend.py#L140), [`asarray`](src/xvasim/backend.py#L147), [`zeros`](src/xvasim/backend.py#L154), [`linspace`](src/xvasim/backend.py#L168)), element-wise math ([`exp`](src/xvasim/backend.py#L214), [`log`](src/xvasim/backend.py#L221), [`sqrt`](src/xvasim/backend.py#L226)), reductions ([`diff`](src/xvasim/backend.py#L175), [`cumsum`](src/xvasim/backend.py#L182), [`mean`](src/xvasim/backend.py#L200)), linear algebra ([`matmul`](src/xvasim/backend.py#L246), [`cholesky`](src/xvasim/backend.py#L251)), and random variate generation ([`standard_normal`](src/xvasim/backend.py#L256)).
- **Concrete Implementations**:
  - [`NumPyBackend`](src/xvasim/backend.py#L263): Default CPU backend wrapping NumPy and `np.random.default_rng`.
  - [`PyTorchBackend`](src/xvasim/backend.py#L371): PyTorch execution supporting CPU, CUDA, and Apple Silicon MPS devices with zero-copy NumPy interoperability.
  - [`CuPyBackend`](src/xvasim/backend.py#L513): Native NVIDIA CUDA GPU acceleration using CuPy.
  - [`JAXBackend`](src/xvasim/backend.py#L628): XLA-compiled accelerated CPU, GPU, and TPU execution using JAX.
- **Backend Management**:
  - [`is_backend_available`](src/xvasim/backend.py#L86): Non-destructive check verifying whether a package (`torch`, `cupy`, `jax`) is installed without importing it.
  - [`available_backends`](src/xvasim/backend.py#L107): Lists all backends currently installed on the host machine.
  - [`get_backend`](src/xvasim/backend.py#L757): Retrieves the active backend or instantiates a backend for a specified device.
  - [`set_backend`](src/xvasim/backend.py#L791): Sets the global default backend.
  - [`use_backend`](src/xvasim/backend.py#L803): Context manager that activates a scoped backend in thread-local storage (`_THREAD_LOCAL`).

### 3. Numba JIT Numerical Acceleration: [`src/xvasim/jit.py`](src/xvasim/jit.py)

Hot simulation loops and calibration objectives are compiled into native machine code using Numba:

- **Compilation Fallback**: Lines [`L50-L69`](src/xvasim/jit.py#L50-L69) inspect Numba availability. If Numba is absent or disabled via `NUMBA_DISABLE_JIT=1`, a transparent no-op decorator is substituted, ensuring complete functionality on pure Python environments.
- **Compiled Credit Kernels**:
  - [`credit_survival_probability_kernel`](src/xvasim/jit.py#L78): JIT-compiled closed-form CIR survival probabilities $P_{\text{surv}}(0, t)$ evaluated on 1D contiguous arrays.
  - [`credit_calibration_objective_kernel`](src/xvasim/jit.py#L127): Evaluates the sum-of-squares objective function during L-BFGS-B optimization directly over numeric arrays without Python object allocation.
- **Compiled Simulation Stepping Kernels**:
  - [`cir_simulate_paths_kernel`](src/xvasim/jit.py#L169): Vectorized Euler-Maruyama stepping with Full Truncation ensuring non-negative hazard/interest rates.
  - [`lgm_simulate_paths_kernel`](src/xvasim/jit.py#L211): Gaussian state stepping with mean-reversion decay $e^{-\kappa \Delta t} \approx 1 - \kappa \Delta t$ and piecewise volatility scaling.
  - [`vasicek_simulate_paths_kernel`](src/xvasim/jit.py#L247): Ornstein-Uhlenbeck short-rate stepping.
  - [`hull_white_simulate_paths_kernel`](src/xvasim/jit.py#L284): Gaussian short rate stepping incorporating time-dependent drift $\theta(t)$.
  - [`heston_simulate_paths_kernel`](src/xvasim/jit.py#L324): Couples the spot FX process with the CIR variance process using the Lord et al. Full Truncation scheme and correlated Brownian draws.
- **Discount Path Integration**:
  - [`discount_path_kernel`](src/xvasim/jit.py#L403): Vectorized trapezoidal numerical integration computing cumulative path-wise discount factors $D(0, t_j) = \exp\left(-\int_0^{t_j} r(s)ds\right)$ in a single native pass.
- **Generic Dispatcher**:
  - [`simulate_model_paths_kernel`](src/xvasim/jit.py#L453): Dispatches model type strings (`"cir"`, `"lgm"`, `"vasicek"`, `"hull_white"`, `"heston"`) to their compiled stepping routines.

### 4. Quasi-Monte Carlo (QMC) & Variance Reduction: [`src/xvasim/qmc.py`](src/xvasim/qmc.py)

Low-discrepancy quasi-random sequences provide faster numerical convergence ($O(N^{-1})$ vs standard PRNG $O(N^{-1/2})$):

- **Sequence Types**: [`RandomSequenceType`](src/xvasim/qmc.py#L45) enumerates `PSEUDO`, `SOBOL`, `HALTON`, and `LATIN_HYPERCUBE`.
- **Thread-Safe LRU Cache**: [`QMCSequenceCache`](src/xvasim/qmc.py#L109) maintains an LRU dictionary protected by a mutex lock, tracking hits, misses, and eviction. Access via [`get_qmc_cache`](src/xvasim/qmc.py#L213) and [`clear_qmc_cache`](src/xvasim/qmc.py#L218).
- **Stateful Sequence Generator**: [`QMCSequenceGenerator`](src/xvasim/qmc.py#L223) tracks state across consecutive simulation batches, drawing progressive samples via [`draw`](src/xvasim/qmc.py#L281) and Brownian increments via [`draw_increments`](src/xvasim/qmc.py#L307).
- **Variate Generation**:
  - [`generate_normal_draws`](src/xvasim/qmc.py#L373): Draws samples from the unit hypercube $[0, 1)^d$ and maps them to standard normal variates using the inverse Gaussian CDF $\Phi^{-1}$ (`scipy.special.ndtri`). Applies Owen scrambling to Sobol/Halton sequences for unbiased Monte Carlo error estimation.
  - [`cached_normal_draws`](src/xvasim/qmc.py#L344): Generates or returns cached draws to accelerate Greek bump-and-reval sensitivities.
  - [`generate_brownian_increments`](src/xvasim/qmc.py#L483): Produces scaled Brownian increments $\Delta W_k = Z_k \sqrt{\Delta t_k}$ across single- or multi-factor processes.
- **Convergence Benchmarking**:
  - [`compare_t0_npv_fitting`](src/xvasim/qmc.py#L528): Compares empirical variance, standard error, and Variance Reduction Factor (VRF) across pseudo-random and quasi-random generators.

### 5. Day Count & Date Utilities: [`src/xvasim/utils.py`](src/xvasim/utils.py)

- [`dates_to_years`](src/xvasim/utils.py#L6): Converts arbitrary date representations (ISO string, `datetime.date`, `numpy.datetime64`) into year fractions using the standard ACT/365.25 market convention relative to a reference valuation date.

### 6. Modular Stochastic Models Framework: [`src/xvasim/models/`](src/xvasim/models/)

A decoupled, pluggable architecture allows any stochastic process to drive interest rates, FX spot, credit spreads, or inflation.

#### Base Interfaces: [`src/xvasim/models/base.py`](src/xvasim/models/base.py)
- [`RiskFactorType`](src/xvasim/models/base.py#L29): Enum for asset classes (`INTEREST_RATE`, `FX`, `CREDIT`, `INFLATION`, `EQUITY`, `COMMODITY`).
- [`StochasticModel`](src/xvasim/models/base.py#L49): ABC requiring `risk_factor_type`, `model_name`, and `num_factors`.
- [`InterestRateModel`](src/xvasim/models/base.py#L70): Base contract for 1-factor short-rate and state models. Exposes base discount curve properties ([`discount_curve_yrs`](src/xvasim/models/base.py#L84), [`discount_factors`](src/xvasim/models/base.py#L90)), curve log-linear interpolation ([`interpolate_discount_factor`](src/xvasim/models/base.py#L95)), forward rates ([`instantaneous_forward`](src/xvasim/models/base.py#L125)), short rates ([`short_rate`](src/xvasim/models/base.py#L143)), zero-coupon bonds ([`zero_coupon_bond`](src/xvasim/models/base.py#L159)), discount paths ([`discount_path`](src/xvasim/models/base.py#L173)), and simulation ([`simulate_paths`](src/xvasim/models/base.py#L190)).
- [`CreditModel`](src/xvasim/models/base.py#L235): Base contract for hazard rate models with [`survival_probability`](src/xvasim/models/base.py#L261), [`marginal_pd`](src/xvasim/models/base.py#L273), and spread calibration ([`calibrate_from_spreads`](src/xvasim/models/base.py#L244)).
- [`FXModel`](src/xvasim/models/base.py#L287): Base contract for FX market models requiring [`spot_fx`](src/xvasim/models/base.py#L295), domestic discount factor ([`domestic_discount_factor`](src/xvasim/models/base.py#L301)), foreign discount factor ([`foreign_discount_factor`](src/xvasim/models/base.py#L313)), and path simulation ([`simulate_paths`](src/xvasim/models/base.py#L325)).
- [`InflationModel`](src/xvasim/models/base.py#L340): Base contract for CPI and inflation models with [`base_cpi`](src/xvasim/models/base.py#L348), forward CPI ([`forward_cpi`](src/xvasim/models/base.py#L354)), par ZCIS swap rate ([`zero_coupon_inflation_swap_rate`](src/xvasim/models/base.py#L366)), and joint path simulation ([`simulate_paths`](src/xvasim/models/base.py#L381)).

#### Dynamic Registry & Factory: [`src/xvasim/models/registry.py`](src/xvasim/models/registry.py)
- [`ModelRegistry`](src/xvasim/models/registry.py#L33): Central thread-safe dictionary mapping `(RiskFactorType, model_name)` pairs to concrete model classes. Decorate any subclass with `@ModelRegistry.register("interest_rate", "my_model")` to register it dynamically.
- Factories: [`create_ir_model`](src/xvasim/models/registry.py#L175), [`create_credit_model`](src/xvasim/models/registry.py#L195), [`create_fx_model`](src/xvasim/models/registry.py#L215), [`create_inflation_model`](src/xvasim/models/registry.py#L235).
- Introspection: [`list_available_models`](src/xvasim/models/registry.py#L255) returns registered names by risk factor.

#### Concrete Interest Rate Models: [`src/xvasim/models/ir/`](src/xvasim/models/ir/)
- **Linear Gauss-Markov (LGM)**: [`LGMModel`](src/xvasim/models/ir/lgm.py#L57) and [`LGMParams`](src/xvasim/models/ir/lgm.py#L28). Formulates zero-coupon bonds via Gaussian state variable $x(t)$. Exposes helpers [`h_function`](src/xvasim/models/ir/lgm.py#L176), [`zeta`](src/xvasim/models/ir/lgm.py#L191), [`sigma_at`](src/xvasim/models/ir/lgm.py#L225), analytical normal swaptions [`swaption_price_normal`](src/xvasim/models/ir/lgm.py#L303), swaption calibration [`calibrate_to_swaptions`](src/xvasim/models/ir/lgm.py#L240), and state simulation [`simulate_paths`](src/xvasim/models/ir/lgm.py#L388).
- **Two-Factor Linear Gauss-Markov (Two-Factor LGM)**: [`TwoFactorLGM`](src/xvasim/models/ir/two_factor_lgm.py#L39) and [`TwoFactorLGMParams`](src/xvasim/models/ir/two_factor_lgm.py#L22). Combines two independent Gaussian factors sharing mean-reversion speed $\kappa_{\text{ann}}$ into a combined state $x = x_1 + x_2$ with accumulated variance $\zeta(t) = \zeta_1(t) + \zeta_2(t)$ (equivalently effective volatility $\sigma_{\text{eff}}(t) = \sqrt{\sigma_1^2(t) + \sigma_2^2(t)}$ on the shared piecewise-constant volatility grid). All inherited LGM analytic machinery (bonds, accumulated variance, swaption normal prices) applies to the combined state. Registry keys: `two_factor_lgm`, `two_factor_gaussian`.
- **Hull-White 1-Factor (HW1F)**: [`HullWhite1FModel`](src/xvasim/models/ir/hull_white.py#L53) and [`HullWhite1FParams`](src/xvasim/models/ir/hull_white.py#L33). Exactly fits the input term structure via analytical $B(t, T)$ ([`b_function`](src/xvasim/models/ir/hull_white.py#L125)) and $\alpha(t)$ ([`alpha`](src/xvasim/models/ir/hull_white.py#L140)).
- **Vasicek Short Rate**: [`VasicekModel`](src/xvasim/models/ir/vasicek.py#L49) and [`VasicekParams`](src/xvasim/models/ir/vasicek.py#L28). Mean-reverting Ornstein-Uhlenbeck short rate with closed-form term structure generation when no curve is provided.
- **Cox-Ingersoll-Ross (CIR)**: [`CIRInterestRateModel`](src/xvasim/models/ir/cir.py#L51) and [`CIRInterestRateParams`](src/xvasim/models/ir/cir.py#L28). Non-negative square-root diffusion with Feller condition checking ([`is_feller_satisfied`](src/xvasim/models/ir/cir.py#L120)).

#### Concrete Credit Model: [`src/xvasim/models/credit/`](src/xvasim/models/credit/)
- **CIR Hazard Rate**: [`CIRHazardRateModel`](src/xvasim/models/credit/cir.py#L57) and [`CIRHazardRateParams`](src/xvasim/models/credit/cir.py#L28). Closed-form survival curve $P_{\text{surv}}(0, t) = A(t)\exp(-B(t)\lambda_0)$ ([`survival_probability`](src/xvasim/models/credit/cir.py#L104)), marginal default probabilities ([`marginal_pd`](src/xvasim/models/credit/cir.py#L127)), and self-calibration via L-BFGS-B ([`calibrate_from_spreads`](src/xvasim/models/credit/cir.py#L152)).

#### Concrete FX Models: [`src/xvasim/models/fx/`](src/xvasim/models/fx/)
- **Two-Currency Multi-Factor**: [`TwoCurrencyFXModel`](src/xvasim/models/fx/two_currency.py#L49) and [`TwoCurrencyFXParams`](src/xvasim/models/fx/two_currency.py#L26). Couples domestic interest rates, foreign interest rates, and spot FX with a full $3\times3$ correlation matrix. Adjusts foreign rate drift for quanto effects under the domestic measure ($\rho_{f, S} \sigma_f \sigma_{\text{fx}}$). Supports arbitrary decoupled IR models via [`from_ir_models`](src/xvasim/models/fx/two_currency.py#L88).
- **Garman-Kohlhagen (Black-Scholes FX)**: [`GarmanKohlhagenFXModel`](src/xvasim/models/fx/garman_kohlhagen.py#L54) and [`GarmanKohlhagenFXParams`](src/xvasim/models/fx/garman_kohlhagen.py#L27). Log-normal spot FX with flat rates or discount curve overrides. Analytical European option pricing via [`closed_form_option_price`](src/xvasim/models/fx/garman_kohlhagen.py#L168).
- **Heston Stochastic Volatility**: [`HestonFXModel`](src/xvasim/models/fx/heston.py#L60) and [`HestonFXParams`](src/xvasim/models/fx/heston.py#L26). 2-factor model coupling spot FX with a CIR variance process $v(t)$ and correlation $\rho_{S, v}$. Semi-analytical option pricing via [`closed_form_option_price`](src/xvasim/models/fx/heston.py#L195). Self-calibration to market Risk Reversal and Butterfly quotes via [`calibrate_to_rr_bf`](src/xvasim/models/fx/heston.py#L213), market quote conversion via [`convert_rr_bf_to_strikes_and_vols`](src/xvasim/models/fx/heston.py#L799), and Malz (1997) continuous delta smile via [`malz_delta_smile`](src/xvasim/models/fx/heston.py#L999).

#### Concrete Inflation Models: [`src/xvasim/models/inflation/`](src/xvasim/models/inflation/)
- **Jarrow-Yildirim (JY)**: [`JarrowYildirimModel`](src/xvasim/models/inflation/jarrow_yildirim.py#L102) and [`JarrowYildirimParams`](src/xvasim/models/inflation/jarrow_yildirim.py#L80). 3-factor system coupling nominal rate, real rate (with foreign quanto drift), and CPI index $I(t)$ under the nominal measure. Evaluates forward CPI ([`forward_cpi`](src/xvasim/models/inflation/jarrow_yildirim.py#L184)) and par swap rates ([`zero_coupon_inflation_swap_rate`](src/xvasim/models/inflation/jarrow_yildirim.py#L215)). Returns [`InflationSimulationResult`](src/xvasim/models/inflation/jarrow_yildirim.py#L35) supporting 4-tuple unpacking (`times, x_nom, x_real, cpi`).
- **Black CPI Forward**: [`BlackInflationModel`](src/xvasim/models/inflation/black_inflation.py#L50) and [`BlackInflationParams`](src/xvasim/models/inflation/black_inflation.py#L27). Martingale forward-CPI log-normal model with nominal and real discount curves. Analytical ZCIS rates ([`zero_coupon_inflation_swap_rate`](src/xvasim/models/inflation/black_inflation.py#L129)) and CPI options ([`price_consumer_price_index_option_analytical`](src/xvasim/models/inflation/black_inflation.py#L143)).

### 7. Derivative Pricing Engine: [`src/xvasim/pricing_engine.py`](src/xvasim/pricing_engine.py)

Contains primary Monte Carlo pricers and analytical closed-form benchmarks:

- **Data Containers & Enums**:
  - [`OptionType`](src/xvasim/pricing_engine.py#L140): `CALL` and `PUT`.
  - [`SwapLegType`](src/xvasim/pricing_engine.py#L152): `FIXED` and `FLOATING`.
  - [`PricingResult`](src/xvasim/pricing_engine.py#L169): Standard dictionary with attribute access (`res.price`, `res.std_error`, `res.analytical_benchmark_price`).
- **Interest Rate Derivatives**:
  - Vanilla IRS: [`price_interest_rate_swap`](src/xvasim/pricing_engine.py#L2050) & [`benchmark_price_interest_rate_swap`](src/xvasim/pricing_engine.py#L2009).
  - Forward Rate Agreement (FRA): [`price_forward_rate_agreement`](src/xvasim/pricing_engine.py#L2288) & [`benchmark_price_forward_rate_agreement`](src/xvasim/pricing_engine.py#L2247).
  - European Swaption: [`price_swaption`](src/xvasim/pricing_engine.py#L2447) & [`benchmark_price_swaption`](src/xvasim/pricing_engine.py#L2398). Exact LGM benchmark evaluates the conditional expectation $\mathbb{E}^{\mathbb{Q}}[D(0, T_0) \mid x(T_0)]$ via [`_lgm_swaption_benchmark`](src/xvasim/pricing_engine.py#L2636) with a kink-aware Gauss-Legendre split at the exercise boundary.
  - Bermudan Swaption: [`price_bermudan_swaption`](src/xvasim/pricing_engine.py#L3847) & [`benchmark_price_bermudan_swaption`](src/xvasim/pricing_engine.py#L3783). Exact LGM state-space backward induction ([`_lgm_bermudan_benchmark`](src/xvasim/pricing_engine.py#L3453)) on the rolling $T$-forward state with Gaussian-smoother continuation and critical exercise boundary extraction ([`_first_sign_change`](src/xvasim/pricing_engine.py#L3435)). Model-agnostic cross-fitted Longstaff-Schwartz LSM pricer ([`_bermudan_lsm_price`](src/xvasim/pricing_engine.py#L3692)).
  - Cap / Floor: [`price_cap_floor`](src/xvasim/pricing_engine.py#L2942) & [`benchmark_price_cap_floor`](src/xvasim/pricing_engine.py#L2857). Exact LGM caplet valuation via 2D Gauss-Hermite over $(x(T_i), I(T_{i+1}))$ via [`_lgm_joint_moments`](src/xvasim/pricing_engine.py#L2763).
  - STIR Future: [`price_stir_future`](src/xvasim/pricing_engine.py#L3222) & [`benchmark_price_stir_future`](src/xvasim/pricing_engine.py#L3149). Evaluates expected forward rate $\mathbb{E}[L]$ without discounting via 1D Gauss-Hermite, reporting the convexity adjustment.
- **Credit Derivatives**:
  - Single-Name CDS: [`price_credit_default_swap`](src/xvasim/pricing_engine.py#L4033) & [`benchmark_price_credit_default_swap`](src/xvasim/pricing_engine.py#L3973). Evaluates protection and premium legs using survival probabilities, par-spread extraction, and optional IR discounting.
- **Cross-Currency & FX Derivatives**:
  - Cross-Currency Swap: [`price_cross_currency_swap`](src/xvasim/pricing_engine.py#L4236) & [`benchmark_price_cross_currency_swap`](src/xvasim/pricing_engine.py#L4170). Multi-currency fixed/floating swap with optional principal notional exchanges.
  - FX Forward: [`price_foreign_exchange_forward`](src/xvasim/pricing_engine.py#L651) & [`benchmark_price_foreign_exchange_forward`](src/xvasim/pricing_engine.py#L589). Covered Interest Parity (CIP) pricing.
  - European FX Option: [`price_foreign_exchange_option`](src/xvasim/pricing_engine.py#L862) & [`benchmark_price_foreign_exchange_option`](src/xvasim/pricing_engine.py#L749). Garman-Kohlhagen and Heston semi-analytical benchmarks.
  - FX Digital Option: [`price_digital_option`](src/xvasim/pricing_engine.py#L1130) & [`benchmark_price_digital_option`](src/xvasim/pricing_engine.py#L1002). Cash-or-nothing and asset-or-nothing digitals with zero-volatility intrinsic fallbacks.
- **Inflation Derivatives**:
  - Zero-Coupon Inflation Swap: [`price_zero_coupon_inflation_swap`](src/xvasim/pricing_engine.py#L1585) & [`benchmark_price_zero_coupon_inflation_swap`](src/xvasim/pricing_engine.py#L1311).
  - Year-on-Year Inflation Swap: [`price_year_on_year_inflation_swap`](src/xvasim/pricing_engine.py#L1667) & [`benchmark_price_year_on_year_inflation_swap`](src/xvasim/pricing_engine.py#L1471). Black drift-less forward-CPI pricing and Jarrow-Yildirim real-rate variance / real-CPI covariance convexity adjustment.
  - CPI Option: [`price_consumer_price_index_option`](src/xvasim/pricing_engine.py#L1871) & [`benchmark_price_consumer_price_index_option`](src/xvasim/pricing_engine.py#L1771).
- **Calibration Helpers**:
  - [`calibrate_ir_model_to_swaptions`](src/xvasim/pricing_engine.py#L450): Model-agnostic calibration of piecewise volatility $\sigma(t)$ to market normal ATM swaption volatilities.
  - [`calibrate_fx_model_to_rr_bf`](src/xvasim/pricing_engine.py#L552): Model-agnostic calibration of FX models (Heston, Garman-Kohlhagen) to market Risk Reversal ($\text{RR}_{25}$, $\text{RR}_{10}$) and Butterfly ($\text{BF}_{25}$, $\text{BF}_{10}$) quotes.

### 8. Portfolio, Netting Sets & CSA Collateral: [`src/xvasim/portfolio.py`](src/xvasim/portfolio.py)

Bridges derivative pricing and counterparty risk aggregation:

- **Trade Protocol**: Structural protocol [`Trade`](src/xvasim/portfolio.py#L87) requiring `trade_id`, `maturity_yrs`, `notional`, and conditional path valuation `value_paths(sim)`.
- **Concrete Trades**:
  - [`FXForwardTrade`](src/xvasim/portfolio.py#L148): Foreign exchange forward contract.
  - [`FXEuropeanOptionTrade`](src/xvasim/portfolio.py#L177): European call/put FX option.
- **Market Simulation**:
  - [`MarketSimulation`](src/xvasim/portfolio.py#L223): Frozen dataclass packaging shared simulated state arrays (times, discount curves, FX spot).
  - [`simulate_market`](src/xvasim/portfolio.py#L578): Generates market paths from any registered FX model.
- **CSA Collateral Agreements**:
  - [`CSA`](src/xvasim/portfolio.py#L394): Bilateral collateral parameters: receiving threshold (`threshold_recv`), posting threshold (`threshold_post`), Minimum Transfer Amount (`mta`), and `independent_amount`, plus extended collateral modelling: collateral reinvestment (`reinvestment_rate_ann`) and initial-margin segregation (`im_segregated`).
  - [`compute_collateral_balance`](src/xvasim/portfolio.py#L432): Calculates the net path-wise posted/received collateral balance $C_{i,j}$ honoring bilateral thresholds and the MTA dead-band.
  - **Extended CSA modelling**:
    - **Rehypothecation**: Collateral balances held by the firm may be reinvested in its investment book at the annualised rate `reinvestment_rate_ann`. When positive, the rate supersedes the collateral remuneration rate for the COLVA remuneration leg (funding cost of posted collateral is unchanged).
    - **Initial-margin segregation**: When `im_segregated=True`, posted initial margin is segregated (held by the central counterparty) and excluded from CSA collateral netting; the unnetted exposure is instead accounted for through the funding/IM stack (MVA).
- **Portfolio & Netting**:
  - [`Portfolio`](src/xvasim/portfolio.py#L457): Netting set container enforcing duplicate trade ID validation and optional CSA agreement.
  - [`PortfolioExposureResult`](src/xvasim/portfolio.py#L533): Dataclass containing per-trade MTM, net portfolio MTM, uncollateralized exposure, collateral balance, and collateralized credit exposure $\max(\text{MTM}_{i,j} - C_{i,j}, 0)$.
  - [`compute_portfolio_exposure`](src/xvasim/portfolio.py#L673): Evaluates trades on simulated market paths and aggregates netted exposure.
  - [`simulate_portfolio_exposure`](src/xvasim/portfolio.py#L760): Simulates market paths and computes netted exposure in a single call.
- **End-to-End Portfolio XVA Ledger**:
  - [`compute_portfolio_xva`](src/xvasim/portfolio.py#L816): Runs the full workflow: market simulation $\to$ portfolio exposure $\to$ CSA collateral balance $\to$ CIR credit calibration $\to$ full XVA ledger (CVA, DVA, FVA with FCA/FBA, KVA, MVA, COLVA) + exposure profile (EE, EPE, PFE percentiles).

### 9. CVA & Valuation Adjustments (XVA) Engine: [`src/xvasim/cva_engine.py`](src/xvasim/cva_engine.py)

The analytical and Monte Carlo calculation suite for all regulatory and economic valuation adjustments:

- **Credit Calibration & Marginal PDs**:
  - [`compute_marginal_pd`](src/xvasim/cva_engine.py#L149): Calibrates the CIR hazard rate model against market credit spreads and extracts discrete-bucket marginal default probabilities $\Delta \text{PD}_j = P_{\text{surv}}(0, t_{j-1}) - P_{\text{surv}}(0, t_j)$.
- **Counterparty Exposure Profiling**:
  - [`compute_exposure_profile`](src/xvasim/cva_engine.py#L991): Computes Expected Exposure (EE), Expected Positive Exposure (EPE), Expected Negative Exposure (ENE), Effective EPE, Peak Potential Future Exposure (Max PFE), and arbitrary quantile curves ($95\%$, $99\%$).
- **Valuation Adjustment Calculations**:
  - **CVA**: [`compute_cva`](src/xvasim/cva_engine.py#L186) aggregates counterparty credit risk across exposure, marginal PD, discount factor, and Loss Given Default (LGD). Memory-efficient chunked streaming via [`compute_cva_chunked`](src/xvasim/cva_engine.py#L262).
  - **DVA**: [`compute_dva`](src/xvasim/cva_engine.py#L328) prices own-default benefit on negative exposure.
  - **FVA**: [`compute_fva`](src/xvasim/cva_engine.py#L409) calculates funding costs and benefits, decomposing into **FCA** (funding cost on positive exposure / borrowing spread) and **FBA** (funding benefit on negative exposure / deposit spread).
  - **KVA**: [`compute_kva`](src/xvasim/cva_engine.py#L504) prices the cost of holding regulatory capital (CCAR / Basel capital charge on EPE).
  - **MVA**: [`compute_mva`](src/xvasim/cva_engine.py#L578) evaluates the cost of funding posted initial margin $\text{IM} = \alpha \times \text{PFE}(p)$.
  - **COLVA**: [`compute_colva`](src/xvasim/cva_engine.py#L661) evaluates collateral funding adjustments on the CSA collateral balance $C_{i,j}$, split into funding cost (`colva_funding`) and remuneration benefit (`colva_remuneration`). The remuneration leg uses the collateral reinvestment rate (`collateral_reinvestment_rate_ann`) when rehypothecation applies.
- **Master XVA Aggregator**:
  - [`compute_total_xva`](src/xvasim/cva_engine.py#L759): Executes a single-pass vector aggregation returning `{cva, dva, fca, fba, fva, kva, mva, colva, colva_funding, colva_remuneration, total_xva}` where $\text{Total} = \text{CVA} - \text{DVA} + \text{FVA} + \text{KVA} + \text{MVA} + \text{COLVA}$.

### 10. Forward-Mode Automatic Differentiation Greeks: [`src/xvasim/greeks.py`](src/xvasim/greeks.py)

Computes exact risk sensitivities without finite-difference noise or re-simulation:

- **Dual Number Arithmetic**:
  - [`Dual`](src/xvasim/greeks.py#L53): First-order dual number carrying value $v$ and gradient $g$ ($x + \epsilon g$).
  - [`Dual2`](src/xvasim/greeks.py#L99): Second-order dual number carrying value $v$, gradient $g$, and Hessian diagonal $h$ ($x + \epsilon_1 g + \tfrac{1}{2}\epsilon_1^2 h$).
- **Mathematical Chain Rules**: Hand-crafted exact derivatives for [`dual_exp`](src/xvasim/greeks.py#L304), [`dual_log`](src/xvasim/greeks.py#L319), [`dual_sqrt`](src/xvasim/greeks.py#L334), [`dual_erf`](src/xvasim/greeks.py#L338), [`dual_norm_cdf`](src/xvasim/greeks.py#L354), [`dual_relu`](src/xvasim/greeks.py#L370), and [`dual_mean`](src/xvasim/greeks.py#L383).
- **Public Greeks API**:
  - [`compute_greeks`](src/xvasim/greeks.py#L621): Evaluates Greeks via `"autodiff"` (exact analytical forward AD through closed-form pricing) or `"monte_carlo"` (pathwise AD on frozen QMC draws with standard error).
  - [`GreeksResult`](src/xvasim/greeks.py#L776): Result container supporting dict and attribute access for `delta`, `gamma`, `vega`, `rho_domestic`, and `rho_foreign`.

### 11. Test Suite Architecture: [`tests/`](tests/)

The test suite ensures mathematical correctness, numerical stability, and API conformance across 456 automated tests:

- **Shared Fixtures & Helpers**:
  - [`tests/conftest.py`](tests/conftest.py): Pytest configuration, random seeds, and standard curve fixtures.
  - [`tests/helpers/assertions.py`](tests/helpers/assertions.py): Statistical assertions (`assert_mc_price_close_to_benchmark`, `assert_symmetric_matrix`).
  - [`tests/helpers/test_curves.py`](tests/helpers/test_curves.py): Flat, upward, and downward test discount curves.
- **Unit Tests (`tests/unit/`)**:
  - `models/`: Isolated tests for base contracts ([`test_base.py`](tests/unit/models/test_base.py)), registry ([`test_registry.py`](tests/unit/models/test_registry.py)), IR models ([`test_lgm.py`](tests/unit/models/ir/test_lgm.py), [`test_two_factor_lgm.py`](tests/unit/models/ir/test_two_factor_lgm.py), [`test_hull_white.py`](tests/unit/models/ir/test_hull_white.py), [`test_vasicek.py`](tests/unit/models/ir/test_vasicek.py), [`test_cir_ir.py`](tests/unit/models/ir/test_cir_ir.py)), credit models ([`test_cir_credit.py`](tests/unit/models/credit/test_cir_credit.py)), FX models ([`test_two_currency.py`](tests/unit/models/fx/test_two_currency.py), [`test_garman_kohlhagen.py`](tests/unit/models/fx/test_garman_kohlhagen.py), [`test_heston.py`](tests/unit/models/fx/test_heston.py)), and inflation models ([`test_black_inflation.py`](tests/unit/models/inflation/test_black_inflation.py), [`test_jarrow_yildirim.py`](tests/unit/models/inflation/test_jarrow_yildirim.py)).
  - `pricing/`: Dedicated test suites for each pricer and benchmark ([`test_irs.py`](tests/unit/pricing/test_irs.py), [`test_fra.py`](tests/unit/pricing/test_fra.py), [`test_swaption.py`](tests/unit/pricing/test_swaption.py), [`test_bermudan_swaption.py`](tests/unit/pricing/test_bermudan_swaption.py), [`test_cap_floor.py`](tests/unit/pricing/test_cap_floor.py), [`test_stir_future.py`](tests/unit/pricing/test_stir_future.py), [`test_cds.py`](tests/unit/pricing/test_cds.py), [`test_xccy.py`](tests/unit/pricing/test_xccy.py), [`test_fx_forward.py`](tests/unit/pricing/test_fx_forward.py), [`test_fx_option.py`](tests/unit/pricing/test_fx_option.py), [`test_fx_digital.py`](tests/unit/pricing/test_fx_digital.py), [`test_inflation_pricing.py`](tests/unit/pricing/test_inflation_pricing.py), [`test_pricing_result.py`](tests/unit/pricing/test_pricing_result.py)).
  - `cva/`: XVA calculations, chunked evaluation, and CIR calibration ([`test_cva_engine.py`](tests/unit/cva/test_cva_engine.py)).
  - `portfolio/`: Trades, netting sets, CSA collateral, and exposure ([`test_portfolio.py`](tests/unit/portfolio/test_portfolio.py)).
  - `greeks/`: AD arithmetic, chain rules, and per-model seed dispatch ([`test_greeks.py`](tests/unit/greeks/test_greeks.py)).
  - `qmc/`: Sequence uniformity, scrambling, and caching ([`test_qmc.py`](tests/unit/qmc/test_qmc.py)).
  - Core subsystems: Backend hardware abstraction ([`test_backend.py`](tests/unit/test_backend.py)), JIT kernels ([`test_jit.py`](tests/unit/test_jit.py)), and utilities ([`test_utils.py`](tests/unit/utils/test_utils.py)).
- **Integration Tests (`tests/integration/`)**:
  - [`test_cross_model_simulation.py`](tests/integration/test_cross_model_simulation.py): Multi-model joint simulation across IR, FX, and Inflation.
  - [`test_portfolio_cva_pipeline.py`](tests/integration/test_portfolio_cva_pipeline.py): End-to-end uncollateralized CVA pipeline.
  - [`test_portfolio_xva_pipeline.py`](tests/integration/test_portfolio_xva_pipeline.py): End-to-end CSA collateralized multi-asset XVA ledger.
- **Benchmarks (`tests/benchmarks/`)**:
  - [`test_analytical_vs_mc.py`](tests/benchmarks/test_analytical_vs_mc.py): Statistical convergence of Monte Carlo pricers toward analytical benchmarks across growing path counts.
  - [`test_greeks_autodiff.py`](tests/benchmarks/test_greeks_autodiff.py): Exact equivalence between forward-mode AD and analytical Black-76 formulas, plus convergence to central finite differences.
  - [`test_path_convergence.py`](tests/benchmarks/test_path_convergence.py): Convergence rates of PRNG vs QMC Sobol sequences.

---

## 🧮 Mathematical Foundations & Stochastic Differential Equations (SDEs)

### 1. Interest Rate Models

#### Linear Gauss-Markov (LGM) Model
> Implemented in [`LGMModel`](src/xvasim/models/ir/lgm.py#L57) and [`lgm_simulate_paths_kernel`](src/xvasim/jit.py#L211).

The LGM state variable $x(t)$ evolves as a zero-mean Gaussian diffusion:

$$dx(t) = -\kappa\,x(t)\,dt + \sigma(t)\,dW(t), \quad x(0) = 0$$

The zero-coupon bond price $P(t, T)$ under the domestic numeraire is given by:

$$P(t,T) = \frac{P(0,T)}{P(0,t)}\exp\!\left(-H(T)\,x(t) - \tfrac{1}{2}\bigl(H(T)^2 - H(t)^2\bigr)\zeta(t)\right)$$

where:
$$H(t) = \frac{1 - e^{-\kappa t}}{\kappa}, \quad \zeta(t) = \int_0^t \sigma(s)^2 e^{-2\kappa(t-s)} ds$$

#### Hull-White 1-Factor (HW1F) Model
> Implemented in [`HullWhite1FModel`](src/xvasim/models/ir/hull_white.py#L53) and [`hull_white_simulate_paths_kernel`](src/xvasim/jit.py#L284).

Exact term-structure fitting Gaussian short-rate model under the risk-neutral measure $\mathbb{Q}$:

$$dr(t) = (\theta(t) - a r(t))\,dt + \sigma\,dW(t)$$

where $\theta(t) = \frac{\partial f(0,t)}{\partial t} + a f(0,t) + \frac{\sigma^2}{2a}(1 - e^{-2at})$ fits the initial zero-coupon discount curve $P(0, t)$, with analytical bond price:

$$P(t, T) = A(t, T)\exp(-B(t, T) r(t)), \quad B(t, T) = \frac{1 - e^{-a(T-t)}}{a}$$

#### Vasicek Short-Rate Model
> Implemented in [`VasicekModel`](src/xvasim/models/ir/vasicek.py#L49) and [`vasicek_simulate_paths_kernel`](src/xvasim/jit.py#L247).

Mean-reverting Ornstein-Uhlenbeck short-rate process:

$$dr(t) = \kappa(\theta - r(t))\,dt + \sigma\,dW(t)$$

#### Cox-Ingersoll-Ross (CIR) Interest Rate Model
> Implemented in [`CIRInterestRateModel`](src/xvasim/models/ir/cir.py#L51) and [`cir_simulate_paths_kernel`](src/xvasim/jit.py#L169).

Mean-reverting square-root diffusion guaranteeing non-negative interest rates when the Feller condition $2\kappa\theta \ge \sigma^2$ holds:

$$dr(t) = \kappa(\theta - r(t))\,dt + \sigma\sqrt{r(t)}\,dW(t)$$

---

### 2. Foreign Exchange (FX) Models

#### Garman-Kohlhagen (Black-Scholes FX) Model
> Implemented in [`GarmanKohlhagenFXModel`](src/xvasim/models/fx/garman_kohlhagen.py#L54) and [`closed_form_option_price`](src/xvasim/models/fx/garman_kohlhagen.py#L168).

Under the domestic risk-neutral measure $\mathbb{Q}_d$, the spot exchange rate $S(t)$ (domestic currency per unit foreign currency) evolves as:

$$\frac{dS(t)}{S(t)} = (r_d(t) - r_f(t))\,dt + \sigma_{\text{fx}}\,dW(t)$$

The closed-form analytical benchmark for European call ($C$) and put ($P$) options is:

$$C = P_d(0, T) \left[ F\,N(d_1) - K\,N(d_2) \right], \quad P = P_d(0, T) \left[ K\,N(-d_2) - F\,N(-d_1) \right]$$

where $F = S_0 \frac{P_f(0, T)}{P_d(0, T)}$ and $d_1 = \frac{\ln(F/K) + \frac{1}{2}\sigma_{\text{fx}}^2 T}{\sigma_{\text{fx}}\sqrt{T}}, \; d_2 = d_1 - \sigma_{\text{fx}}\sqrt{T}$.

#### Heston Stochastic Volatility FX Model
> Implemented in [`HestonFXModel`](src/xvasim/models/fx/heston.py#L60) and [`heston_simulate_paths_kernel`](src/xvasim/jit.py#L324).

Captures volatility smile and skew by modeling instantaneous FX variance $v(t)$ as a CIR process:

$$\frac{dS(t)}{S(t)} = (r_d(t) - r_f(t))\,dt + \sqrt{v(t)}\,dW_S(t)$$

$$dv(t) = \kappa_v (\theta_v - v(t))\,dt + \sigma_v \sqrt{v(t)}\,dW_v(t)$$

with instantaneous Brownian motion correlation $d\langle W_S, W_v \rangle_t = \rho_{S, v}\,dt$.

##### FX Volatility Smile & Risk Reversal / Butterfly Calibration
> Implemented in [`convert_rr_bf_to_strikes_and_vols`](src/xvasim/models/fx/heston.py#L799), [`malz_delta_smile`](src/xvasim/models/fx/heston.py#L999), [`HestonFXModel.calibrate_to_rr_bf`](src/xvasim/models/fx/heston.py#L213), and [`calibrate_fx_model_to_rr_bf`](src/xvasim/pricing_engine.py#L552).

In FX options markets, volatility surfaces are standardly quoted using ATM volatility $\sigma_{\text{ATM}}$, 25-delta (and optional 10-delta) Risk Reversals $\text{RR}_{\Delta}$, and Butterflies $\text{BF}_{\Delta}$:

$$\sigma_{\text{call}}(\Delta) = \sigma_{\text{ATM}} + \text{BF}_{\Delta} + \frac{1}{2}\text{RR}_{\Delta}, \qquad \sigma_{\text{put}}(\Delta) = \sigma_{\text{ATM}} + \text{BF}_{\Delta} - \frac{1}{2}\text{RR}_{\Delta}$$

Option strikes are mapped from Black-Scholes forward-delta ($d_1 = \Phi^{-1}(\Delta)$) or spot-delta ($d_1 = \Phi^{-1}(\Delta / P_f)$) conventions:

$$K_{\text{call}} = F \exp\left( -d_1 \sigma_C \sqrt{T} + \frac{1}{2}\sigma_C^2 T \right), \qquad K_{\text{put}} = F \exp\left( d_1 \sigma_P \sqrt{T} + \frac{1}{2}\sigma_P^2 T \right)$$

The continuous volatility smile is parameterized via the Malz (1997) formula for call delta $\Delta \in (0, 1)$:

$$\sigma(\Delta) = \sigma_{\text{ATM}} - 2 \cdot \text{RR}_{25} \cdot (\Delta - 0.5) + 16 \cdot \text{BF}_{25} \cdot (\Delta - 0.5)^2$$

Heston parameters $(v_0, \kappa, \theta, \sigma_v, \rho)$ are calibrated to minimize the Vega-normalized pricing error across all quotes:

$$\min_{\boldsymbol{\theta}} \sum_{i} \left( \frac{P_{\text{Heston}}(K_i, T_i; \boldsymbol{\theta}) - P_{\text{market}}(K_i, T_i)}{\mathcal{V}_i} \right)^2 \approx \sum_{i} \left( \sigma_{\text{Heston}}(K_i, T_i) - \sigma_{\text{market}}(K_i, T_i) \right)^2$$

#### Two-Currency Multi-Factor FX Model
> Implemented in [`TwoCurrencyFXModel`](src/xvasim/models/fx/two_currency.py#L49).

Couples stochastic domestic interest rates $r_d(t)$, foreign interest rates $r_f(t)$ under the domestic pricing measure with a quanto drift adjustment, and the spot FX rate $S(t)$ with a $3 \times 3$ correlation structure:

$$\begin{pmatrix} dW_d(t) \\ dW_f(t) \\ dW_S(t) \end{pmatrix} \sim \mathcal{N}\left(\mathbf{0}, \begin{pmatrix} 1 & \rho_{d, f} & \rho_{d, S} \\ \rho_{d, f} & 1 & \rho_{f, S} \\ \rho_{d, S} & \rho_{f, S} & 1 \end{pmatrix} dt \right)$$

Under the domestic risk-neutral measure $\mathbb{Q}_d$, the foreign short rate acquires a quanto adjustment:
$$dr_f(t) = \left( \theta_f(t) - a_f r_f(t) - \rho_{f, S} \sigma_f(t) \sigma_{\text{fx}} \right) dt + \sigma_f(t)\,dW_f^{\mathbb{Q}_d}(t)$$

---

### 3. Counterparty Credit & Hazard Rate Models

#### Cox-Ingersoll-Ross (CIR) Hazard Rate Model
> Implemented in [`CIRHazardRateModel`](src/xvasim/models/credit/cir.py#L57) and [`credit_survival_probability_kernel`](src/xvasim/jit.py#L78).

The stochastic default intensity (hazard rate) $\lambda(t)$ is modeled as:

$$d\lambda(t) = \kappa(\theta - \lambda(t))\,dt + \sigma\sqrt{\lambda(t)}\,dW(t)$$

The closed-form survival probability curve is:

$$P_{\text{surv}}(0, t) = \mathbb{E}\left[\exp\left(-\int_0^t \lambda(s)\,ds\right)\right] = A(t)\exp(-B(t)\lambda_0)$$

where:
$$\gamma = \sqrt{\kappa^2 + 2\sigma^2}, \quad B(t) = \frac{2(e^{\gamma t} - 1)}{(\gamma + \kappa)(e^{\gamma t} - 1) + 2\gamma}, \quad A(t) = \left[ \frac{2\gamma e^{(\kappa + \gamma)t/2}}{(\gamma + \kappa)(e^{\gamma t} - 1) + 2\gamma} \right]^{\frac{2\kappa\theta}{\sigma^2}}$$

#### Path-Wise Credit Valuation Adjustment (CVA)
> Implemented in [`compute_cva`](src/xvasim/cva_engine.py#L186).

$$\text{CVA} = \text{LGD} \times \frac{1}{N_{\text{paths}}} \sum_{i=1}^{N_{\text{paths}}} \sum_{j=1}^{N_{\text{dates}}} \text{Exposure}_{i,j} \times \Delta \text{PD}_{i,j} \times D_{i,j}$$

#### Full XVA Suite (DVA / FVA / KVA / MVA / COLVA)
> Implemented in [`compute_total_xva`](src/xvasim/cva_engine.py#L759).

- **DVA**: Own-bank debit valuation adjustment on negative exposure ([`compute_dva`](src/xvasim/cva_engine.py#L328)).
- **FVA**: Funding valuation adjustment decomposed into its two symmetric legs ([`compute_fva`](src/xvasim/cva_engine.py#L409)): **FCA** prices the funding cost of cash outflows (positive exposure / EE) at the borrowing spread; **FBA** prices the funding *benefit* of cash inflows (negative exposure / ENE) at the deposit spread.
- **KVA**: Capital valuation adjustment ([`compute_kva`](src/xvasim/cva_engine.py#L504)) placing the regulatory capital charge on EPE.
- **MVA**: Initial-margin valuation adjustment ([`compute_mva`](src/xvasim/cva_engine.py#L578)) pricing the funding of posted initial margin $\text{IM} = \alpha \times \text{PFE}(p)$.
- **COLVA**: Collateral valuation adjustment ([`compute_colva`](src/xvasim/cva_engine.py#L661)) pricing the funding cost/benefit of the CSA collateral balance, returning `{"colva", "colva_funding", "colva_remuneration"}`. Supports rehypothecation via the collateral reinvestment rate.
- **`compute_total_xva`**: Single-pass aggregator returning $\text{Total} = \text{CVA} - \text{DVA} + \text{FVA} + \text{KVA} + \text{MVA} + \text{COLVA}$, with collateral-balance and reinvestment-rate inputs for the COLVA leg.

All five computations share a common time-discretised form:

$$\text{XVA} = \frac{1}{N_{\text{paths}}} \sum_{i} \sum_{j} \text{RiskExposure}(E_{i,j}) \times \text{Spread}_j \times D_{i,j} \times \Delta t_j$$

---

### 4. Inflation Models

#### Jarrow-Yildirim (JY) Two-Economy Inflation Model
> Implemented in [`JarrowYildirimModel`](src/xvasim/models/inflation/jarrow_yildirim.py#L102).

Under the nominal risk-neutral measure $\mathbb{Q}_n$, the nominal rate $r_n(t)$, real rate $r_r(t)$, and CPI index $I(t)$ evolve as a correlated 3-factor system:

$$dr_n(t) = (\theta_n(t) - a_n r_n(t))\,dt + \sigma_n\,dW_n(t)$$

$$dr_r(t) = \left( \theta_r(t) - a_r r_r(t) - \rho_{r, I} \sigma_r \sigma_I \right) dt + \sigma_r\,dW_r(t)$$

$$\frac{dI(t)}{I(t)} = (r_n(t) - r_r(t))\,dt + \sigma_I\,dW_I(t)$$

with cross-correlations $\rho_{n, r}$, $\rho_{n, I}$, and $\rho_{r, I}$.

#### Black CPI Forward Log-Normal Model
> Implemented in [`BlackInflationModel`](src/xvasim/models/inflation/black_inflation.py#L50).

Under the $T$-forward nominal measure $\mathbb{Q}_n^T$, the forward CPI index $F_I(t, T) = I(t)\frac{P_r(t, T)}{P_n(t, T)}$ is a martingale:

$$\frac{dF_I(t, T)}{F_I(t, T)} = \sigma_I\,dW_I^T(t)$$

Analytical Zero-Coupon Inflation Swap fair rate:
$$S_0(T) = \left( \frac{P_r(0, T)}{P_n(0, T)} \right)^{1/T} - 1$$

---

### 5. Swaption & Bermudan Pricing

All swaption benchmarks are exact under the Linear Gauss-Markov model and share one probabilistic toolkit: the joint Gaussian law of the state $x(t)$ and the path integral $I(t)=\int_0^t e^{-\kappa s}x(s)\,ds$ driving the discount factor.

#### Discount-Factor Decomposition
> Implemented in [`_lgm_state_moments`](src/xvasim/pricing_engine.py#L2594) and [`_lgm_joint_moments`](src/xvasim/pricing_engine.py#L2763).

Under LGM the numeraire ratio is:

$$D(0,t) = P(0,t)\,\exp\!\left(-I(t) - \tfrac{1}{2}\psi_2(t)\right), \qquad I(t) = \int_0^t e^{-\kappa s} x(s)\,ds$$

and $x(t) \sim \mathcal{N}(0, \zeta(t))$ with $\zeta(t) = \int_0^t \sigma(s)^2 e^{-2\kappa(t-s)}ds$. The pair $(x(t), I(t))$ is bivariate Gaussian with:

$$\operatorname{Var}[I] = \iint_0^t e^{-2\kappa\max(u,v)}\zeta(\min(u,v))\,du\,dv, \qquad \operatorname{Cov}[I, x(t)] = e^{-\kappa t}\int_0^t \zeta(s)\,ds, \qquad \psi_2(t) = \int_0^t e^{-2\kappa s}\zeta(s)\,ds$$

Conditioning on the Markovian state gives the exact 1D discount expectation:

$$\mathbb{E}^{\mathbb{Q}}\!\left[D(0,t)\,\middle|\,x(t)=x\right] = P(0,t)\,\exp\!\left(-\text{slope}\,x + \tfrac{1}{2}\text{cond} - \tfrac{1}{2}\psi_2\right)$$

where $\text{slope} = \frac{\operatorname{Cov}[I,x]}{\operatorname{Var}[x]}$ and $\text{cond} = \operatorname{Var}[I] - \text{slope}^2\operatorname{Var}[x]$.

#### European Swaption (`benchmark_price_swaption`)
> Implemented in [`benchmark_price_swaption`](src/xvasim/pricing_engine.py#L2398) and [`_lgm_swaption_benchmark`](src/xvasim/pricing_engine.py#L2636).

For expiry $T_0$, payment dates $T_1<\dots<T_n$ and fixed rate $K$, the swap value in state $x = x(T_0)$ is $V(T_0,x) = (1 - P(T_0,T_n)(x)) - K\,A(T_0,x)$ with $A(T_0,x) = \sum_{i=1}^{n}\tau_i\,P(T_0,T_i)(x)$. The price is the exact conditional expectation:

$$\text{PV} = N\,P(0,T_0)\int_{-\infty}^{\infty}\varphi_{\zeta(T_0)}(x)\,e^{-\text{slope}\,x + \frac{1}{2}\text{cond} - \frac{1}{2}\psi_2}\,\bigl(\pm V(T_0,x)\bigr)^{+}\,dx$$

The integrand has a single kink where $V(T_0,x)=0$ (the exercise boundary extracted via [`_first_sign_change`](src/xvasim/pricing_engine.py#L3435)). The domain is split at that boundary and each smooth piece is integrated with 90-node Gauss-Legendre panels.

#### Bermudan Swaption (`benchmark_price_bermudan_swaption`)
> Implemented in [`benchmark_price_bermudan_swaption`](src/xvasim/pricing_engine.py#L3783) and [`_lgm_bermudan_benchmark`](src/xvasim/pricing_engine.py#L3453).

For co-terminal exercise dates $T_1<\dots<T_N$, backward induction propagates:

$$G_i(x) = \max\Bigl(\text{exercise}_i(x),\; P(T_i,T_{i+1})(x)\,\mathbb{E}^{T_{i+1}}\!\bigl[G_{i+1}(x(T_{i+1}))\,\big|\,x(T_i)=x\bigr]\Bigr), \qquad G_N(x) = \max\bigl(\text{exercise}_N(x), 0\bigr)$$

Under the rolling $T_{i+1}$-forward measure, the state transition is Gaussian with exact drift computed via [`_lgm_forward_measure_drift`](src/xvasim/pricing_engine.py#L3399). Each continuation expectation is evaluated with 80-node Gauss-Hermite quadrature, with the value function represented as a cubic spline on a $\pm 14\sigma$ state grid. The optimal exercise boundary is reported per date as `exercise_boundary_state`.

#### Model-Agnostic LSM Pricer (`price_bermudan_swaption`)
> Implemented in [`price_bermudan_swaption`](src/xvasim/pricing_engine.py#L3847) and [`_bermudan_lsm_price`](src/xvasim/pricing_engine.py#L3692).

Dependent only on the model's `simulate_paths`, `discount_path`, and `zero_coupon_bond` interfaces, this pricer works with any registered interest-rate model. Continuation values are regressed on the basis $[1, s, s^2, x, x^2]$ ([`_lsm_design`](src/xvasim/pricing_engine.py#L3594)) with scale-only column standardization preserving the intercept. Policies are cross-fitted on path halves ([`_lsm_fit_policy`](src/xvasim/pricing_engine.py#L3603) and [`_lsm_value_policy`](src/xvasim/pricing_engine.py#L3647)) to remove in-sample look-ahead bias, producing an unbiased lower bound with standard error. Passing `n_paths=None` returns the exact LGM benchmark directly.

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph HardwareBackend ["Hardware Acceleration & Backends (xvasim.backend)"]
        TensorABC["TensorBackend ABC"]
        NPBackend["NumPyBackend (CPU Default)"]
        TorchBackend["PyTorchBackend (CPU / CUDA / MPS)"]
        CuPyBackend["CuPyBackend (CUDA GPU)"]
        JAXBackend["JAXBackend (XLA CPU / GPU / TPU)"]
        
        TensorABC --> NPBackend
        TensorABC --> TorchBackend
        TensorABC --> CuPyBackend
        TensorABC --> JAXBackend
    end

    subgraph JITEngine ["Numba JIT Numerical Acceleration (xvasim.jit)"]
        JITKernels["Compiled Simulation Kernels <br> cir, lgm, vasicek, hull_white, heston, discount_path"]
        JITCalib["Compiled Calibration Objective & Survival Kernels"]
    end

    subgraph QMCEngine ["Quasi-Monte Carlo & Variance Reduction (xvasim.qmc)"]
        QMCSeq["RandomSequenceType (Sobol, Halton, LHS, PRNG)"]
        QMCCache["QMCSequenceCache & QMCSequenceGenerator"]
        QMCGen["Variate Generation (generate_normal_draws, generate_brownian_increments)"]
        QMCBench["Benchmarking (compare_t0_npv_fitting)"]
    end

    subgraph ModularModels ["Modular Stochastic Models (xvasim.models)"]
        Registry[ModelRegistry & Dynamic Factories <br> create_ir_model, create_fx_model, create_credit_model, create_inflation_model]
        IR[InterestRateModel ABC]
        FX[FXModel ABC]
        Credit[CreditModel ABC]
        Inf[InflationModel ABC]
        
        IR --> LGM[LGMModel]
        IR --> HW[HullWhite1FModel]
        IR --> Vas[VasicekModel]
        IR --> CIR_IR[CIRInterestRateModel]
        
        FX --> TwoCurr[TwoCurrencyFXModel]
        FX --> GK[GarmanKohlhagenFXModel]
        FX --> Hest[HestonFXModel]
        
        Credit --> CIR_Credit[CIRHazardRateModel]
        
        Inf --> JY[JarrowYildirimModel]
        Inf --> BlackInf[BlackInflationModel]
    end

    subgraph PricingEngines ["Pricing & Valuation Engines (xvasim.pricing_engine)"]
        MCPricers["Primary Monte Carlo Pricers <br> price_interest_rate_swap, price_forward_rate_agreement, price_swaption, price_bermudan_swaption, price_cap_floor, price_stir_future, price_credit_default_swap <br> price_cross_currency_swap <br> price_foreign_exchange_forward, price_foreign_exchange_option, price_digital_option <br> price_zero_coupon_inflation_swap, price_year_on_year_inflation_swap, price_consumer_price_index_option"]
        Benchmarks["Analytical Benchmarks <br> benchmark_price_interest_rate_swap, benchmark_price_forward_rate_agreement, benchmark_price_swaption, benchmark_price_bermudan_swaption, benchmark_price_cap_floor, benchmark_price_stir_future, benchmark_price_credit_default_swap <br> benchmark_price_cross_currency_swap <br> benchmark_price_foreign_exchange_forward, benchmark_price_foreign_exchange_option, benchmark_price_digital_option <br> benchmark_price_zero_coupon_inflation_swap, benchmark_price_year_on_year_inflation_swap, benchmark_price_consumer_price_index_option"]
    end

    subgraph GreeksEngine ["Forward-Mode Autodiff Greeks (xvasim.greeks)"]
        DualNumbers["Dual & Dual2 Numbers (gradient & Hessian)"]
        GreeksCalc["compute_greeks (autodiff & pathwise monte_carlo)"]
        DualNumbers --> GreeksCalc
    end

    subgraph PortfolioLayer ["Portfolio & Exposure Layer (xvasim.portfolio)"]
        Trades["Trade protocol <br> FXForwardTrade, FXEuropeanOptionTrade"]
        Sim["MarketSimulation <br> simulate_market"]
        CSABox["CSA Collateral <br> compute_collateral_balance"]
        PortfolioSet["Portfolio (netting set) <br> compute_portfolio_exposure"]
        XVALedger["compute_portfolio_xva <br> full XVA ledger + exposure profile"]
        Trades --> PortfolioSet
        Sim --> PortfolioSet
        CSABox --> PortfolioSet
        PortfolioSet --> XVALedger
    end

    subgraph CVAEngine ["CVA & Valuation Adjustments (xvasim.cva_engine)"]
        CVALedger["compute_total_xva <br> CVA, DVA, FVA (FCA/FBA), KVA, MVA, COLVA"]
        CVAChunked["Chunked Evaluation <br> compute_cva, compute_cva_chunked"]
        Profiles["Exposure Profiling <br> compute_exposure_profile"]
    end

    HardwareBackend --> ModularModels
    HardwareBackend --> MCPricers
    JITEngine --> ModularModels
    JITEngine --> CVAEngine
    QMCEngine --> ModularModels
    QMCEngine --> MCPricers
    ModularModels --> MCPricers
    ModularModels --> Benchmarks
    ModularModels --> CVAEngine
    ModularModels --> Sim
    ModularModels --> GreeksCalc
    Trades --> GreeksCalc
    PortfolioSet --> CVAEngine
    XVALedger --> CVAEngine
```

---

## 📁 Repository & Test Suite Layout

```
XvaSim/
├── pyproject.toml              # Build & dependency config (Hatchling, uv, ruff, pyrefly, pytest, coverage)
├── README.md                   # Authoritative user & developer documentation (this file)
├── AGENTS.md                   # Authoritative agentic rules, architecture & standards
├── docs/                       # Living project documentation
│   ├── PROJECT_TRACKER.md      # Project status, milestones, workstreams, backlog
│   └── FIXES_AND_COVERAGE.md   # Fixes log & test coverage detail
├── src/
│   └── xvasim/
│       ├── __init__.py         # Package root exports
│       ├── backend.py          # TensorBackend hardware abstraction (NumPy, PyTorch, CuPy, JAX)
│       ├── cva_engine.py       # CVA calculation, chunked evaluation & credit calibration
│       ├── greeks.py           # Forward-mode autodiff Greeks engine (Dual/Dual2, compute_greeks)
│       ├── jit.py              # Numba JIT simulation kernels & numerical routines
│       ├── portfolio.py        # Trades, CSA collateral, MarketSimulation, Portfolio netting sets & portfolio XVA
│       ├── pricing_engine.py   # MC & analytical pricing for IR (incl. swaptions/Bermudan), FX & inflation derivatives
│       ├── qmc.py              # QMC sequences, sequence caching & variance reduction
│       ├── utils.py            # Date conversion (dates_to_years)
│       └── models/             # Modular stochastic models framework
│           ├── __init__.py     # Models package exports
│           ├── base.py         # Base ABCs (RiskFactorType, StochasticModel, InterestRateModel, etc.)
│           ├── registry.py     # ModelRegistry & dynamic factory functions
│           ├── ir/             # Interest rate models (LGM, Hull-White 1F, Vasicek, CIR)
│           ├── credit/         # Credit models (CIR hazard rate)
│           ├── fx/             # FX models (TwoCurrencyFXModel, GarmanKohlhagenFXModel, HestonFXModel)
│           └── inflation/      # Inflation models (JarrowYildirimModel, BlackInflationModel)
└── tests/                      # Full test suite (Dual compatibility: Pytest & Unittest)
    ├── conftest.py             # Shared pytest fixtures & configuration
    ├── helpers/                # Test curve builders & assertion helpers
    │   ├── assertions.py       # Statistical and pricing comparison assertions
    │   └── test_curves.py      # Flat, upward, and downward mock discount curves
    ├── unit/                   # Isolated unit tests
    │   ├── cva/                # CVA calculation & CIR calibration tests
    │   ├── greeks/             # Autodiff Greeks engine tests (AD rules, per-model dispatch, error paths)
    │   ├── models/             # Model-specific tests (IR, FX, Credit, Inflation, base, registry)
    │   ├── portfolio/          # Portfolio / netting-set exposure & XVA ledger tests
    │   ├── pricing/            # Pricing engine tests (IRS, XCCY, swaptions & Bermudan, FX, Inflation, internals)
    │   ├── qmc/                # Quasi-Monte Carlo variate & convergence tests
    │   ├── test_backend.py     # Hardware acceleration & tensor backend tests
    │   ├── test_jit.py         # Compiled numerical kernels tests
    │   └── utils/              # Helper utilities tests
    ├── integration/            # Multi-model simulations & portfolio CVA pipeline tests
    └── benchmarks/             # Analytical benchmark vs Monte Carlo convergence tests (incl. AD Greeks)
```

---

## 📐 Units & Naming Conventions

Strictly enforced across all public APIs and parameters:
*   **Time & Tenors**: Must use suffix `_yrs` (e.g. `maturity_yrs`, `tenors_yrs`, `pay_freq_yrs`). 6 months = `0.5`.
*   **Rates, Volatilities & Spreads**: Must use suffix `_ann` (e.g. `kappa_ann`, `sigma_ann`, `fx_vol_ann`, `cpi_vol_ann`). 2.5% = `0.025`.

---

## 🚀 Installation & Setup

This project uses [uv](https://github.com/astral-sh/uv) for fast, deterministic package management.

### Prerequisites
*   Python >= 3.14
*   `uv` installed on your system.

```bash
# Clone & install dependencies
git clone https://github.com/osp709/XvaSim.git
cd XvaSim
uv sync
```

---

## 💡 Quick Start Examples

### 1. Pricing an Interest Rate Swap (Monte Carlo with Analytical Benchmark)

```python
import numpy as np
from xvasim import (
    HullWhite1FModel,
    benchmark_price_interest_rate_swap,
    price_interest_rate_swap,
)

# 1. Calibrate initial discount curve
tenors_yrs = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
dfs = np.exp(-0.03 * tenors_yrs)

# 2. Instantiate Hull-White 1-Factor model
hw_model = HullWhite1FModel(
    a_ann=0.03,
    sigma_ann=0.01,
    discount_curve_yrs=tenors_yrs,
    discount_factors=dfs,
)

# 3. Price 5-year IRS via Monte Carlo (default 10,000 paths)
mc_result = price_interest_rate_swap(
    model=hw_model,
    fixed_rate_ann=0.03,
    tenor_yrs=5.0,
    pay_freq_yrs=0.5,
    notional=10_000_000.0,
    is_payer=True,
    n_paths=50_000,
    seed=42,
)

# 4. Compute closed-form analytical benchmark
bench_result = benchmark_price_interest_rate_swap(
    model=hw_model,
    fixed_rate_ann=0.03,
    tenor_yrs=5.0,
    pay_freq_yrs=0.5,
    notional=10_000_000.0,
    is_payer=True,
)

print(f"Monte Carlo Swap PV:    ${mc_result['price']:,.2f} ± ${mc_result['std_error']:,.2f}")
print(f"Analytical Benchmark:   ${bench_result['price']:,.2f}")
print(f"Fair Par Swap Rate:     {mc_result['fair_swap_rate']:.4%}")
print(f"Forward Annuity (PV01): {mc_result['annuity']:,.4f}")
```

### 2. Pricing a Cross-Currency Swap (XCCY)

```python
import numpy as np
from xvasim import (
    HullWhite1FModel,
    SwapLegType,
    TwoCurrencyFXModel,
    price_cross_currency_swap,
)

tenors_yrs = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
dom_dfs = np.exp(-0.03 * tenors_yrs)
for_dfs = np.exp(-0.015 * tenors_yrs)

dom_ir = HullWhite1FModel(a_ann=0.03, sigma_ann=0.01, discount_curve_yrs=tenors_yrs, discount_factors=dom_dfs)
for_ir = HullWhite1FModel(a_ann=0.02, sigma_ann=0.008, discount_curve_yrs=tenors_yrs, discount_factors=for_dfs)

fx_model = TwoCurrencyFXModel(
    domestic_ir_model=dom_ir,
    foreign_ir_model=for_ir,
    spot_fx=1.20,
    fx_vol_ann=0.10,
    correlation_matrix=np.array([
        [ 1.0,  0.3, -0.1],
        [ 0.3,  1.0,  0.2],
        [-0.1,  0.2,  1.0],
    ]),
)

xccy_res = price_cross_currency_swap(
    model=fx_model,
    domestic_rate_ann=0.03,
    foreign_spread_ann=0.0,
    domestic_leg_type=SwapLegType.FIXED,
    foreign_leg_type=SwapLegType.FLOATING,
    tenor_yrs=5.0,
    foreign_notional=1_000_000.0,
    exchange_notionals=True,
    n_paths=30_000,
    seed=42,
)

print(f"XCCY Simulated PV (USD): ${xccy_res['price']:,.2f} ± ${xccy_res['std_error']:,.2f}")
print(f"Analytical Benchmark:    ${xccy_res['analytical_benchmark_price']:,.2f}")
print(f"Fair Foreign Spread:     {xccy_res['fair_foreign_spread'] * 10_000:.2f} bps")
```

### 3. Pricing Inflation Derivatives (ZCIS & CPI Options)

```python
import numpy as np
from xvasim import (
    BlackInflationModel,
    OptionType,
    price_consumer_price_index_option,
    price_zero_coupon_inflation_swap,
)

tenors_yrs = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 10.0])
nom_dfs = np.exp(-0.035 * tenors_yrs)
real_dfs = np.exp(-0.015 * tenors_yrs)

inf_model = BlackInflationModel(
    nominal_discount_curve_yrs=tenors_yrs,
    nominal_discount_factors=nom_dfs,
    real_discount_curve_yrs=tenors_yrs,
    real_discount_factors=real_dfs,
    base_cpi=100.0,
    cpi_vol_ann=0.015,
)

# 1. Zero-Coupon Inflation Swap
zcis_res = price_zero_coupon_inflation_swap(
    model=inf_model,
    strike_rate_ann=0.02,
    maturity_yrs=5.0,
    notional=1_000_000.0,
    is_payer=True,
)
print(f"ZCIS Monte Carlo PV:    ${zcis_res['price']:,.2f} (Benchmark: ${zcis_res['analytical_benchmark_price']:,.2f})")
print(f"Par Inflation Rate:     {zcis_res['fair_swap_rate']:.4%}")

# 2. CPI Inflation Caplet Option
cpi_opt = price_consumer_price_index_option(
    model=inf_model,
    strike_rate_ann=0.02,
    maturity_yrs=3.0,
    notional=100_000.0,
    option_type=OptionType.CALL,
)
print(f"CPI Caplet Simulated PV: ${cpi_opt['price']:,.2f} (Benchmark: ${cpi_opt['analytical_benchmark_price']:,.2f})")
```

### 4. Portfolio CVA Simulation with CIR Credit Model

```python
import numpy as np
from xvasim import (
    compute_cva,
    compute_exposure_profile,
    compute_marginal_pd,
    dates_to_years,
)

valuation_date = "2026-07-11"
dates = ["2027-07-11", "2028-07-11", "2029-07-11", "2031-07-11", "2033-07-11", "2036-07-11"]
tenors_yrs = dates_to_years(dates, valuation_date)
credit_spreads_ann = np.array([0.0150, 0.0180, 0.0210, 0.0250, 0.0270, 0.0300])

# 1. Calibrate CIR hazard rate model & marginal default probabilities
marginal_pds = compute_marginal_pd(credit_spreads_ann, tenors_yrs)

# 2. Generate simulated exposure paths
n_paths = 5_000
n_dates = len(tenors_yrs)
np.random.seed(42)
exposure = np.maximum(np.random.normal(loc=50_000.0, scale=15_000.0, size=(n_paths, n_dates)), 0.0)
discount_factor = np.tile(np.exp(-0.03 * tenors_yrs), (n_paths, 1))
marginal_pd_matrix = np.tile(marginal_pds, (n_paths, 1))

# 3. Compute Exposure Profiles (EE, EPE, PFE percentiles)
exp_profile = compute_exposure_profile(exposure, percentiles=(95.0, 99.0))
print(f"Expected Positive Exposure (EPE): ${exp_profile['epe']:,.2f}")
print(f"Peak Potential Future Exposure (Max PFE): ${exp_profile['max_pfe']:,.2f}")

# 4. Compute Portfolio CVA
cva = compute_cva(
    exposure=exposure,
    marginal_pd=marginal_pd_matrix,
    discount_factor=discount_factor,
    loss_given_default=0.60,
)
print(f"Calculated Portfolio CVA: ${cva:,.2f}")

# 5. Full XVA ledger (DVA / FVA / KVA / MVA + total) in a single pass
from xvasim import compute_total_xva

dt = np.diff(np.concatenate(([0.0], tenors_yrs)))
own_marginal_pd = compute_marginal_pd(credit_spreads_ann * 0.6, tenors_yrs)
own_pd_matrix = np.tile(own_marginal_pd, (n_paths, 1))

total_xva = compute_total_xva(
    exposure=exposure,
    time_steps_yrs=dt,
    discount_factor=discount_factor,
    counterparty_marginal_pd=marginal_pd_matrix,
    own_marginal_pd=own_pd_matrix,
    counterparty_lgd=0.60,
    own_lgd=0.55,
    funding_spread_borrow_ann=0.004,
    capital_charge_ann=0.08,
)
print(f"Total XVA: ${total_xva['total_xva']:,.2f} "
      f"(CVA ${total_xva['cva']:,.2f}, DVA ${total_xva['dva']:,.2f}, "
      f"FVA ${total_xva['fva']:,.2f}, KVA ${total_xva['kva']:,.2f}, MVA ${total_xva['mva']:,.2f})")
```

### 5. Quasi-Monte Carlo (QMC) Variance Reduction Benchmarking

```python
from xvasim import (
    GarmanKohlhagenFXModel,
    OptionType,
    RandomSequenceType,
    compare_t0_npv_fitting,
    price_foreign_exchange_option,
)

gk_model = GarmanKohlhagenFXModel(
    spot_fx=1.20, domestic_rate_ann=0.03, foreign_rate_ann=0.015, fx_vol_ann=0.12
)

# Benchmark pricing variance across PRNG, Sobol, and Halton
comparison = compare_t0_npv_fitting(
    pricer_fn=price_foreign_exchange_option,
    pricer_kwargs={
        "params": gk_model,
        "strike": 1.20,
        "maturity_yrs": 1.0,
        "notional": 100_000.0,
        "option_type": OptionType.CALL,
        "n_steps": 1,
    },
    methods=(
        RandomSequenceType.PSEUDO,
        RandomSequenceType.SOBOL,
        RandomSequenceType.HALTON,
    ),
    n_paths=4096,
    seeds=(10, 20, 30, 40, 50),
)

for method, stats in comparison["methods"].items():
    vrf = stats.get("variance_reduction_factor", 1.0)
    print(f"{method:>8}: Variance={stats['variance']:.4f}, VRF={vrf:.1f}x, MAE={stats['mean_absolute_error']:.4f}")
```

### 6. Hardware Acceleration & Multi-Device Tensor Backends

```python
import numpy as np
from xvasim import (
    available_backends,
    get_backend,
    is_backend_available,
    use_backend,
)

print(f"Available Backends: {[b.value for b in available_backends()]}")

# 1. Inspect current active backend
backend = get_backend()
print(f"Default Active Backend: {backend.name.value} on {backend.device}")

# 2. Execute risk calculations in scoped PyTorch or GPU context (if installed)
if is_backend_available("torch"):
    with use_backend("torch", device="cuda:0") as gpu_backend:
        data = gpu_backend.linspace(0.0, 5.0, 10)
        exp_data = gpu_backend.exp(data)
        print(f"Executed on GPU backend: {gpu_backend.device}")
```

### 7. Stateful QMC Generator & Cached Sequence Sensitivity Analysis

```python
import numpy as np
from xvasim import (
    QMCSequenceGenerator,
    RandomSequenceType,
    cached_normal_draws,
    clear_qmc_cache,
)

# 1. Draw cached normal variates for fast bump-and-reval Greeks
draws_base = cached_normal_draws(n_paths=10_000, dimension=5, random_type="sobol", seed=42)
draws_bumped = cached_normal_draws(n_paths=10_000, dimension=5, random_type="sobol", seed=42)
assert draws_base is not draws_bumped  # Isolated copies returned from cache

# 2. Stateful sequence progression across simulation batches
generator = QMCSequenceGenerator(dimension=4, random_type=RandomSequenceType.SOBOL, seed=42)
batch_1 = generator.draw(n_paths=2048)
batch_2 = generator.draw(n_paths=2048)
print(f"Total points drawn consecutively: {generator.total_drawn}")
clear_qmc_cache()
```

### 8. Memory-Efficient Streaming CVA on Massive Portfolios

```python
import numpy as np
from xvasim import compute_cva_chunked

n_dates = 10
marginal_pd = np.full(n_dates, 0.005)
discount_factor = np.exp(-0.03 * np.linspace(0.5, 5.0, n_dates))

# Generator streaming 100,000 paths in memory-friendly 10,000-path chunks
def stream_portfolio_exposure():
    rng = np.random.default_rng(42)
    for _ in range(10):
        yield np.maximum(rng.standard_normal((10_000, n_dates)) * 100_000.0, 0.0)

# Compute aggregated CVA across all 100k paths without RAM overflow
streamed_cva = compute_cva_chunked(
    exposure_chunks=stream_portfolio_exposure(),
    marginal_pd=marginal_pd,
    discount_factor=discount_factor,
    loss_given_default=0.60,
    use_numexpr=True,
)
print(f"Streaming Portfolio CVA: ${streamed_cva:,.2f}")
```

### 9. Model-Agnostic Calibration & Decoupled Multi-Factor Models

```python
import numpy as np
from xvasim import (
    HullWhite1FModel,
    LGMModel,
    TwoCurrencyFXModel,
    calibrate_ir_model_to_swaptions,
)

tenors_yrs = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
dfs = np.exp(-0.03 * tenors_yrs)

# 1. Model-agnostic interest rate calibration to ATM swaption normal volatilities
calibrated_params = calibrate_ir_model_to_swaptions(
    swaption_expiries_yrs=np.array([1.0, 2.0, 5.0]),
    swap_tenors_yrs=np.array([5.0, 5.0, 5.0]),
    market_normal_vols_ann=np.array([0.0080, 0.0085, 0.0090]),
    curve_yrs=tenors_yrs,
    curve_dfs=dfs,
    fixed_rates_ann=np.array([0.03, 0.03, 0.03]),
    kappa_ann=0.03,
    model_type="lgm",
)
lgm_model = LGMModel(calibrated_params)

# 2. Decoupled multi-factor FX model using arbitrary interest rate components
foreign_hw = HullWhite1FModel(a_ann=0.02, sigma_ann=0.008, discount_curve_yrs=tenors_yrs, discount_factors=dfs)
fx_model = TwoCurrencyFXModel.from_ir_models(
    domestic=lgm_model,
    foreign=foreign_hw,
    spot_fx=1.25,
    fx_vol_ann=0.11,
    correlation_matrix=np.eye(3),
)
```

### 10. FX Option Smile & Risk Reversal / Butterfly Calibration (Heston FX)

```python
import numpy as np
from xvasim import (
    HestonFXModel,
    calibrate_fx_model_to_rr_bf,
    convert_rr_bf_to_strikes_and_vols,
    malz_delta_smile,
)

# 1. Market quotes: ATM volatility, 25-delta Risk Reversal & Butterfly (1y EUR/USD)
spot_fx = 1.10
maturity_yrs = 1.0
atm_vol_ann = 0.10
rr_25_ann = -0.015  # 25D Call vol - 25D Put vol (downward skew)
bf_25_ann = 0.003   # 25D Strangle vol - ATM vol (smile convexity)

# 2. Convert market quotes to strikes, vols, and Black-Scholes benchmark prices
smile_data = convert_rr_bf_to_strikes_and_vols(
    spot_fx=spot_fx,
    maturity_yrs=maturity_yrs,
    atm_vol_ann=atm_vol_ann,
    rr_25_ann=rr_25_ann,
    bf_25_ann=bf_25_ann,
    domestic_rate_ann=0.02,
    foreign_rate_ann=0.01,
    delta_type="forward",
    atm_convention="atm_forward",
)
print("Strikes (25P, ATM, 25C):", np.round(smile_data["strikes"], 4))
print("Vols (25P, ATM, 25C):", np.round(smile_data["vols"], 4))

# 3. Continuous Malz (1997) smile evaluation across deltas
deltas = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
interpolated_vols = malz_delta_smile(deltas, atm_vol_ann, rr_25_ann, bf_25_ann)
print("Malz Smile Vols:", np.round(interpolated_vols, 4))

# 4. Calibrate Heston stochastic volatility model parameters
calibrated_params = calibrate_fx_model_to_rr_bf(
    spot_fx=spot_fx,
    maturity_yrs=maturity_yrs,
    atm_vol_ann=atm_vol_ann,
    rr_25_ann=rr_25_ann,
    bf_25_ann=bf_25_ann,
    domestic_rate_ann=0.02,
    foreign_rate_ann=0.01,
    fixed_kappa=2.5,
    model_type="heston",
)
calibrated_heston = HestonFXModel(calibrated_params)
print(f"Calibrated Heston: v0={calibrated_heston.v_0:.5f}, "
      f"theta={calibrated_heston.theta_ann:.5f}, "
      f"sigma_v={calibrated_heston.sigma_v_ann:.5f}, "
      f"rho={calibrated_heston.rho:.5f}")
```

### 11. Portfolio & Netting-Set XVA (FX)

```python
import numpy as np
from xvasim import (
    CSA,
    FXEuropeanOptionTrade,
    FXForwardTrade,
    GarmanKohlhagenFXModel,
    Portfolio,
    compute_portfolio_exposure,
    compute_portfolio_xva,
    simulate_market,
)

# 1. FX market model (Garman-Kohlhagen, deterministic curves)
fx_model = GarmanKohlhagenFXModel(
    spot_fx=1.20, fx_vol_ann=0.15,
    domestic_rate_ann=0.03, foreign_rate_ann=0.02,
)

# 2. Netting set of FX trades (forex notionals make all values in domestic ccy)
portfolio = Portfolio(
    portfolio_id="fx_book",
    trades=[
        FXForwardTrade("fwd_long", 1_000_000.0, strike_fx=1.22, maturity_yrs=3.0),
        FXForwardTrade("fwd_short", -300_000.0, strike_fx=1.19, maturity_yrs=2.0),
        FXEuropeanOptionTrade("call", 500_000.0, strike_fx=1.18, maturity_yrs=2.0,
                              option_type="call"),
        FXEuropeanOptionTrade("put", 500_000.0, strike_fx=1.24, maturity_yrs=4.0,
                              option_type="put"),
    ],
)

# 3. Shared market simulation -> netting-set exposure (positive exposure profile)
sim = simulate_market(fx_model, maturity_yrs=5.0, n_steps=10, n_paths=10_000,
                      random_type="sobol", seed=42)
exposure_res = compute_portfolio_exposure(portfolio, sim)
print(exposure_res.exposure.shape)      # (n_paths, n_dates)

# 4. Full XVA ledger in one pass: CVA/DVA/FVA (FCA/FBA)/KVA/MVA/COLVA + profile
credit_tenors_yrs = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
cp_spreads = np.array([0.010, 0.012, 0.016, 0.020, 0.025])
own_spreads = cp_spreads * 0.6
ledger = compute_portfolio_xva(
    portfolio=portfolio,
    fx_model=fx_model,
    maturity_yrs=5.0,
    n_steps=10,
    counterparty_credit_spreads_ann=cp_spreads,
    own_credit_spreads_ann=own_spreads,
    credit_tenors_yrs=credit_tenors_yrs,
    n_paths=10_000,
    random_type="sobol",
    seed=42,
)
print({k: round(v, 2) for k, v in ledger.items()
       if k in ("cva", "dva", "fva", "kva", "mva", "total_xva")})

# 5. Optional CSA collateral: credit exposure is reduced and COLVA is added
secured = Portfolio(
    portfolio_id="fx_book_secured",
    trades=portfolio.trades,
    csa=CSA(threshold_recv=100_000.0, threshold_post=100_000.0,
            mta=50_000.0, independent_amount=25_000.0),
)
secured_ledger = compute_portfolio_xva(
    portfolio=secured,
    fx_model=fx_model,
    maturity_yrs=5.0,
    n_steps=10,
    counterparty_credit_spreads_ann=cp_spreads,
    own_credit_spreads_ann=own_spreads,
    credit_tenors_yrs=credit_tenors_yrs,
    n_paths=10_000,
    random_type="sobol",
    seed=42,
    collateral_rate_ann=0.001,          # collateral remuneration (decimal)
)
print({k: round(v, 2) for k, v in secured_ledger.items()
       if k in ("cva", "colva", "colva_funding", "colva_remuneration")})
print(secured_ledger["collateralized_exposure"].shape)  # (n_paths, n_dates)
```

### 12. Automatic-Differentiation Greeks (`compute_greeks`)

```python
from xvasim import (
    FXEuropeanOptionTrade,
    FXForwardTrade,
    GarmanKohlhagenFXModel,
    OptionType,
    compute_greeks,
)

model = GarmanKohlhagenFXModel(
    spot_fx=1.20,
    fx_vol_ann=0.15,
    domestic_rate_ann=0.03,
    foreign_rate_ann=0.01,
)
option = FXEuropeanOptionTrade(
    trade_id="opt-1",
    notional=1_000_000.0,
    strike_fx=1.20,
    maturity_yrs=1.0,
    option_type=OptionType.CALL,
)

# 1. Analytical forward-mode automatic differentiation (with full Hessian / cross-gammas)
greeks = compute_greeks(option, model)
print(f"Price: {greeks.price:,.2f}, Delta: {greeks.delta:,.2f}, Gamma: {greeks.gamma:,.2f}")
print(f"Vega:  {greeks.vega:,.2f}, Vanna: {greeks.vanna:,.2f}, Volga: {greeks.volga:,.2f}")
print(f"Rho Dom: {greeks.rho_domestic:,.2f}, Rho For: {greeks.rho_foreign:,.2f}")

# 2. Pathwise Monte Carlo automatic differentiation on QMC draws
mc_greeks = compute_greeks(
    option,
    model,
    method="monte_carlo",
    n_paths=16_384,
    random_type="sobol",
    seed=42,
)
print(f"MC Price: {mc_greeks.price:,.2f} ± {mc_greeks.std_error:,.2f}")
print(f"Seeds:    {mc_greeks.available_parameters}")

# 3. Greeks on linear trades (FX forward)
fwd = FXForwardTrade(trade_id="fwd-1", notional=1_000_000.0, strike_fx=1.21, maturity_yrs=1.0)
fwd_greeks = compute_greeks(fwd, model)
print(f"Fwd Delta: {fwd_greeks.delta:,.2f}, Fwd Gamma: {fwd_greeks.gamma:.1f}")
```

### 13. Bermudan Swaption: Exact LGM Benchmark, Exercise Boundary & LSM Lower Bound

```python
import numpy as np
from xvasim import (
    LGMModel,
    LGMParams,
    benchmark_price_bermudan_swaption,
    benchmark_price_swaption,
    price_bermudan_swaption,
)

tenors_yrs = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
lgm = LGMModel(
    LGMParams(
        kappa_ann=0.03,
        sigma_grid_yrs=np.array([10.0]),
        sigma_values_ann=np.array([0.008]),
        discount_curve_yrs=tenors_yrs,
        discount_factors=np.exp(-0.03 * tenors_yrs),
    )
)

exercise_times_yrs = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]

# 1. Exact LGM state-space backward induction (no Monte Carlo)
exact = benchmark_price_bermudan_swaption(
    model=lgm,
    exercise_times_yrs=exercise_times_yrs,
    swap_maturity_yrs=5.0,
    fixed_rate_ann=0.03,
    pay_freq_yrs=0.5,
    notional=1_000.0,
    is_payer=True,
)
print(f"Exact LGM Bermudan PV:    {exact['price']:.8f}")
print(f"Exercise Boundary States: {exact['exercise_boundary_state']}")

# 2. Model-agnostic Longstaff-Schwartz Monte Carlo (cross-fitted lower bound)
lsm = price_bermudan_swaption(
    model=lgm,
    exercise_times_yrs=exercise_times_yrs,
    swap_maturity_yrs=5.0,
    fixed_rate_ann=0.03,
    notional=1_000.0,
    n_paths=50_000,
    n_steps_per_year=20,
    random_type="sobol",
    seed=42,
)
print(f"LSM Cross-Fitted PV:      {lsm['price']:.4f} ± {lsm['std_error']:.4f}")
print(f"Exact Analytical PV:      {lsm['analytical_benchmark_price']:.8f}")

# 3. Passing n_paths=None returns the exact LGM value immediately
exact_direct = price_bermudan_swaption(
    model=lgm,
    exercise_times_yrs=exercise_times_yrs,
    swap_maturity_yrs=5.0,
    fixed_rate_ann=0.03,
    notional=1_000.0,
    n_paths=None,
)
print(f"Direct Exact PV:          {exact_direct['price']:.8f}")

# 4. A single exercise date matches the European swaption exactly
european = benchmark_price_swaption(
    lgm, expiry_yrs=1.0, swap_tenor_yrs=2.0, fixed_rate_ann=0.03, notional=1_000.0,
)
single = benchmark_price_bermudan_swaption(
    lgm, exercise_times_yrs=[1.0], swap_maturity_yrs=3.0, fixed_rate_ann=0.03, notional=1_000.0,
)
print(f"European: {european['price']:.10f} vs Bermudan Single: {single['price']:.10f}")
```

---

## 🧪 Testing & Verification Commands

All quality gates must pass before any contribution is merged:

```bash
# Run full unit & benchmark test suite via Pytest
uv run pytest tests/ -v

# Run full test suite via standard Unittest
uv run python -m unittest discover tests

# Measure test coverage with strict 95% threshold enforcement
uv run coverage run -m pytest tests/
uv run coverage report -m

# Linting and formatting checks (Ruff)
uv run ruff check .

# Strict static type checking (Pyrefly on Python 3.14)
uv run pyrefly check
```
