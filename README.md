<p align="center">
  <img src="assets/logo.png" alt="XvaSim Logo" width="140" />
</p>

# XvaSim

High-performance Python library (`>= 3.14`) for valuation adjustments (CVA, DVA, FVA, KVA, MVA, COLVA), multi-asset derivative pricing, portfolio netting-set exposure, and forward-mode automatic-differentiation Greeks across Interest Rates, FX, Credit, and Inflation.

## Quick Setup & Verification

Uses [`uv`](https://github.com/astral-sh/uv) with Hatchling (`src/` layout). Core dependencies: `numpy`, `scipy`, `numba`, `numexpr`. Optional hardware backends: `torch`, `cupy`, `jax`.

```bash
git clone https://github.com/osp709/XvaSim.git
cd XvaSim
uv sync

# Quality gates
uv run ruff check .
uv run pyrefly check
uv run pytest tests/ -v
uv run python -m unittest discover tests
uv run coverage run -m pytest tests/
uv run coverage report -m   # >= 95.0% required
```

## Architecture & Module Map

```text
XvaSim/
├── pyproject.toml                   # Hatchling, uv, ruff, pyrefly, pytest, coverage config
├── AGENTS.md                        # Authoritative agent rules, invariants & conventions
├── docs/
│   ├── PROJECT_TRACKER.md           # Status snapshot, capabilities & milestones
│   └── FIXES_AND_COVERAGE.md        # Known behavior notes, changelog & per-module coverage
├── examples/
│   └── portfolio_cva_simulation.py  # Standalone multi-asset CVA script
├── src/xvasim/
│   ├── __init__.py                  # Unified public exports
│   ├── backend.py                   # TensorBackend (NumPy, PyTorch, CuPy, JAX)
│   ├── cva_engine.py                # CIR credit calibration, exposure profiles & XVA ledger
│   ├── greeks.py                    # Forward-mode AD (Dual, Dual2) & compute_greeks
│   ├── jit.py                       # Numba @njit simulation & calibration kernels
│   ├── portfolio.py                 # Trade protocol, 8 trades, MarketSimulation, CSA, Portfolio
│   ├── pricing/                     # Modular pricers (ir, bermudan, fx, inflation, credit, cross_currency, calibration, common)
│   ├── qmc.py                       # Sobol/Halton/LHS/PRNG, QMCSequenceCache, QMCSequenceGenerator
│   ├── utils.py                     # dates_to_years (ACT/365.25)
│   └── models/
│       ├── base.py                  # RiskFactorType & model ABCs
│       ├── registry.py              # ModelRegistry & create_*_model factories
│       ├── ir/                      # LGMModel, TwoFactorLGM, HullWhite1FModel, VasicekModel, CIRInterestRateModel
│       ├── credit/                  # CIRHazardRateModel
│       ├── fx/                      # TwoCurrencyFXModel, GarmanKohlhagenFXModel, HestonFXModel
│       └── inflation/               # JarrowYildirimModel, BlackInflationModel
└── tests/
    ├── unit/                        # Isolated tests (models, pricing, cva, portfolio, greeks, qmc, backend, jit, utils)
    ├── integration/                 # Joint multi-model simulation & portfolio CVA/XVA pipelines
    ├── benchmarks/                  # MC-vs-analytical convergence & AD-vs-FD Greeks
    └── external_benchmarks/         # Literature & ORE/QuantLib reference suite (see tests/external_benchmarks/README.md)
```

**Conventions:**
- Tenors and times use suffix `_yrs` (e.g. `maturity_yrs`, `pay_freq_yrs`; 6m = `0.5`).
- Rates, volatilities, and spreads use suffix `_ann` (e.g. `kappa_ann`, `sigma_ann`, `fx_vol_ann`; 2.5% = `0.025`).

---

## API Reference

### 1. Stochastic Models & Registry (`xvasim.models`)

Register custom models via `@ModelRegistry.register(risk_factor, name)`. Construct models directly or through `create_ir_model`, `create_credit_model`, `create_fx_model`, `create_inflation_model`; inspect at runtime via `list_available_models()`.

| Risk Factor | Class | Registry Keys | Params Dataclass | Key Inputs |
| :--- | :--- | :--- | :--- | :--- |
| Interest Rate | [`LGMModel`](src/xvasim/models/ir/lgm.py) | `lgm`, `linear_gauss_markov` | `LGMParams` | `kappa_ann`, piecewise `sigma_*`, discount curve |
| Interest Rate | [`TwoFactorLGM`](src/xvasim/models/ir/two_factor_lgm.py) | `two_factor_lgm`, `two_factor_gaussian` | `TwoFactorLGMParams` | Shared `kappa_ann`, 2-row `sigma_values_ann`, discount curve |
| Interest Rate | [`HullWhite1FModel`](src/xvasim/models/ir/hull_white.py) | `hull_white`, `hull_white_1f`, `hw1f` | `HullWhite1FParams` | `a_ann`, `sigma_ann`, discount curve |
| Interest Rate | [`VasicekModel`](src/xvasim/models/ir/vasicek.py) | `vasicek` | `VasicekParams` | `kappa_ann`, `theta_ann`, `sigma_ann`, `r0_ann` |
| Interest Rate | [`CIRInterestRateModel`](src/xvasim/models/ir/cir.py) | `cir`, `cir_ir`, `cox_ingersoll_ross` | `CIRInterestRateParams` | `kappa_ann`, `theta_ann`, `sigma_ann`, `r0_ann` |
| Credit | [`CIRHazardRateModel`](src/xvasim/models/credit/cir.py) | `cir`, `cir_hazard_rate`, `cox_ingersoll_ross` | `CIRHazardRateParams` | `kappa_ann`, `theta_ann`, `sigma_ann`, `lambda0_ann` |
| FX | [`TwoCurrencyFXModel`](src/xvasim/models/fx/two_currency.py) | `two_currency`, `cross_currency` | `TwoCurrencyFXParams` | Domestic/foreign IR models (`from_ir_models`), `spot_fx`, `fx_vol_ann`, 3x3 corr |
| FX | [`GarmanKohlhagenFXModel`](src/xvasim/models/fx/garman_kohlhagen.py) | `garman_kohlhagen`, `black_scholes`, `gbm` | `GarmanKohlhagenFXParams` | `spot_fx`, `fx_vol_ann`, domestic/foreign rates or curves |
| FX | [`HestonFXModel`](src/xvasim/models/fx/heston.py) | `heston`, `heston_fx` | `HestonFXParams` | `spot_fx`, `v_0`, `kappa_ann`, `theta_ann`, `sigma_v_ann`, `rho`, rates |
| Inflation | [`JarrowYildirimModel`](src/xvasim/models/inflation/jarrow_yildirim.py) | `jarrow_yildirim`, `jy`, `two_factor_hw` | `JarrowYildirimParams` | Nominal/real IR models (`from_ir_models`), `base_cpi`, `cpi_vol_ann`, 3x3 corr |
| Inflation | [`BlackInflationModel`](src/xvasim/models/inflation/black_inflation.py) | `black`, `black_inflation`, `lognormal` | `BlackInflationParams` | Nominal/real discount curves, `base_cpi`, `cpi_vol_ann` |

### 2. Pricing Engine (`xvasim.pricing`)

Monte Carlo (`price_*`) is the primary pricing interface; analytical functions (`benchmark_price_*`) validate MC convergence. All pricers return [`PricingResult`](src/xvasim/pricing/common.py) (`dict` + attribute access: `.price`, `.std_error`, `.analytical_benchmark_price`). Enums: `OptionType` (`CALL`, `PUT`), `SwapLegType` (`FIXED`, `FLOATING`).

| Instrument | Primary MC Pricer | Analytical Benchmark | `n_paths=None` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Vanilla IRS | `price_interest_rate_swap` | `benchmark_price_interest_rate_swap` | Yes | Par swap rate & forward annuity |
| FRA | `price_forward_rate_agreement` | `benchmark_price_forward_rate_agreement` | Yes | Exact forward-rate discounting |
| European Swaption | `price_swaption` | `benchmark_price_swaption` | LGM only | Exact 1D conditioning + split Gauss-Legendre at kink |
| Bermudan Swaption | `price_bermudan_swaption` | `benchmark_price_bermudan_swaption` | LGM only | Backward induction (`exercise_boundary_state`) + cross-fitted LSM |
| Cap / Floor | `price_cap_floor` | `benchmark_price_cap_floor` | LGM only | Exact 2D Gauss-Hermite caplets over $(x(T_i), I(T_{i+1}))$ |
| STIR Future | `price_stir_future` | `benchmark_price_stir_future` | LGM only | Undiscounted $100(1-\mathbb{E}[L])$; reports convexity adjustment |
| Single-Name CDS | `price_credit_default_swap` | `benchmark_price_credit_default_swap` | Yes | Survival-curve legs, par spread, optional IR discounting |
| Cross-Currency Swap | `price_cross_currency_swap` | `benchmark_price_cross_currency_swap` | Yes | Fixed/float combinations + optional notional exchanges |
| FX Forward | `price_foreign_exchange_forward` | `benchmark_price_foreign_exchange_forward` | No | Covered Interest Parity benchmark |
| FX European Option | `price_foreign_exchange_option` | `benchmark_price_foreign_exchange_option` | No | Garman-Kohlhagen / Black-76 / Heston benchmark |
| FX Digital Option | `price_digital_option` | `benchmark_price_digital_option` | No | Cash/asset-or-nothing GK closed form (Heston MC only) |
| Zero-Coupon Inflation Swap | `price_zero_coupon_inflation_swap` | `benchmark_price_zero_coupon_inflation_swap` | Yes | Exact forward CPI parity |
| YoY Inflation Swap | `price_year_on_year_inflation_swap` | `benchmark_price_year_on_year_inflation_swap` | No | Black drift-less vs. JY closed-form convexity adjustment |
| CPI Option | `price_consumer_price_index_option` | `benchmark_price_consumer_price_index_option` | Yes | Black CPI caplet/floorlet + JY integrated variance |

**Calibration & Smile Utilities:**
- `calibrate_ir_model_to_swaptions(..., model_type="lgm")`: piecewise $\sigma(t)$ fit to ATM normal swaption vols.
- `convert_rr_bf_to_strikes_and_vols`: converts 25D/10D $(\sigma_{\text{ATM}}, \text{RR}, \text{BF})$ quotes under `forward`/`spot` delta and `atm_forward`/`dns` conventions.
- `malz_delta_smile`: continuous 3-point quadratic or 5-point quartic delta smile.
- `calibrate_fx_model_to_rr_bf` / `HestonFXModel.calibrate_to_rr_bf`: Vega-weighted L-BFGS-B smile calibration.

### 3. Portfolio, CSA Collateral & XVA (`xvasim.portfolio`, `xvasim.cva_engine`)

- **Trades (`Trade` protocol, `@runtime_checkable`)**:
  - FX: `FXForwardTrade`, `FXEuropeanOptionTrade` (GK, Two-Currency, and Heston via conditional Lewis + BS control variate).
  - IR: `ForwardRateAgreementTrade`, `InterestRateSwapTrade`, `SwaptionTrade`.
  - Inflation: `ZeroCouponInflationSwapTrade`, `YearOnYearInflationSwapTrade`, `CPIOptionTrade`.
- **Simulation & Netting**: `MarketSimulation` + `simulate_market` (supports `fx_model`, `ir_model`, `inflation_model`); `Portfolio` (netting set with optional `CSA`); `compute_portfolio_exposure` / `simulate_portfolio_exposure` returning `PortfolioExposureResult`.
- **Collateral (`CSA` + `compute_collateral_balance`)**: Bilateral `threshold_recv`/`threshold_post`, `mta` dead-band, `independent_amount`, `reinvestment_rate_ann` (rehypothecation rate superseding remuneration rate in COLVA), and `im_segregated` (excludes posted IM from CSA netting so unnetted exposure flows through MVA).
- **XVA Ledger**:
  - End-to-end: `compute_portfolio_xva` (simulate $\to$ net $\to$ collateralize $\to$ calibrate CIR credit $\to$ full XVA + exposure profile).
  - Standalone engines: `compute_marginal_pd`, `compute_exposure_profile` (EE, EPE, ENE, Effective EPE, Max PFE, quantiles), `compute_cva`, `compute_cva_chunked` (streaming + `numexpr`), `compute_dva`, `compute_fva` (`{fca, fba, fva}`), `compute_kva`, `compute_mva`, `compute_colva` (`{colva, colva_funding, colva_remuneration}`), `compute_total_xva`.

### 4. Autodiff Greeks (`xvasim.greeks`)

- `compute_greeks(trade, model, method=...)` returns `GreeksResult` (`price`, `sensitivities`, `hessian`, `delta`, `gamma`, `vega`, `vanna`, `volga`, `convexity`, `rho`, `rho_domestic`, `rho_foreign`, `rho_nominal`, `rho_real`, `cross_gamma(a, b)`).
- Forward-mode AD (`Dual`, `Dual2`) propagates full symmetric Hessians in a single pass across all 8 trade types (`"autodiff"`/`"closed_form"`, incl. LGM swaption implicit boundary-movement Hessians) and pathwise QMC `"monte_carlo"` (`GarmanKohlhagenFXModel`, `BlackInflationModel`).

### 5. Acceleration, QMC & Utilities (`backend.py`, `jit.py`, `qmc.py`, `utils.py`)

- **Tensor Backends**: `available_backends`, `is_backend_available`, `get_backend`, `set_backend`, `use_backend` across `NUMPY`, `TORCH` (CPU/CUDA/MPS), `CUPY` (CUDA), `JAX` (CPU/GPU/TPU).
- **JIT Kernels**: `is_numba_available`, `simulate_model_paths_kernel`, `cir_simulate_paths_kernel`, `lgm_simulate_paths_kernel`, `vasicek_simulate_paths_kernel`, `hull_white_simulate_paths_kernel`, `heston_simulate_paths_kernel`, `discount_path_kernel`, `credit_survival_probability_kernel`, `credit_calibration_objective_kernel`.
- **QMC**: `RandomSequenceType` (`PSEUDO`, `SOBOL`, `HALTON`, `LATIN_HYPERCUBE`), `generate_normal_draws`, `cached_normal_draws`, `generate_brownian_increments`, `QMCSequenceCache` (`get_qmc_cache`, `clear_qmc_cache`), `QMCSequenceGenerator`, `compare_t0_npv_fitting`.
- **Dates**: `dates_to_years` (ACT/365.25).

---

## Mathematical Reference

### Interest Rate Models

- **LGM**: $dx(t)=-\kappa x(t)\,dt+\sigma(t)\,dW(t)$, $r(t)=f(0,t)+e^{-\kappa t}x(t)+\tfrac12 e^{-2\kappa t}\zeta(t)$, $P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\!\left(-(H(T)-H(t))x(t)-\tfrac12(H(T)^2-H(t)^2)\zeta(t)\right)$, $H(t)=\frac{1-e^{-\kappa t}}{\kappa}$, $\zeta(t)=\int_0^t \sigma(s)^2 e^{-2\kappa(t-s)}\,ds$.
- **Two-Factor LGM**: $dx_i=-\kappa x_i\,dt+\sigma_i(t)\,dW_i$, $x=x_1+x_2$, $\zeta=\zeta_1+\zeta_2$, $\sigma_{\text{eff}}(t)=\sqrt{\sigma_1(t)^2+\sigma_2(t)^2}$.
- **Hull-White 1F**: $dr(t)=(\theta(t)-a r(t))\,dt+\sigma\,dW(t)$, $P(t,T)=A(t,T)\exp(-B(t,T)r(t))$, $B(t,T)=\frac{1-e^{-a(T-t)}}{a}$.
- **Vasicek**: $dr(t)=\kappa(\theta-r(t))\,dt+\sigma\,dW(t)$ with closed-form affine bond $A(\tau)\exp(-B(\tau)r(t))$.
- **CIR (IR & Credit)**: $dy(t)=\kappa(\theta-y(t))\,dt+\sigma\sqrt{y(t)}\,dW(t)$ (Full Truncation Euler; non-negative under Feller $2\kappa\theta\ge\sigma^2$).

### LGM Swaptions, Caps & Bermudan Backward Induction

- **Conditioning**: For $I(t)=\int_0^t e^{-\kappa s}x(s)\,ds$, $D(0,t)=P(0,t)\exp(-I(t)-\tfrac12\psi_2(t))$ gives $\mathbb{E}^{\mathbb{Q}}[D(0,t)\mid x(t)=x]=P(0,t)\exp(-\text{slope}\cdot x+\tfrac12\text{cond}-\tfrac12\psi_2)$, where $\text{slope}=\operatorname{Cov}[I,x]/\operatorname{Var}[x]$, $\text{cond}=\operatorname{Var}[I]-\text{slope}^2\operatorname{Var}[x]$.
- **European Swaption**: Integrates $\mathbb{E}^{\mathbb{Q}}[D(0,T_0)\mid x]\,(\pm V(T_0,x))^+$ over $x\sim\mathcal{N}(0,\zeta(T_0))$ via 90-node Gauss-Legendre panels split at the kink $V(T_0,x)=0$.
- **Bermudan Swaption**: Backward induction $G_i(x)=\max(\text{exercise}_i(x), P(T_i,T_{i+1})(x)\,\mathbb{E}^{T_{i+1}}[G_{i+1}(x(T_{i+1}))\mid x])$ on a cubic-spline $\pm 14\sigma$ grid with 80-node Gauss-Hermite continuation; LSM uses cross-fitted $[1,s,s^2,x,x^2]$ regression.

### FX, Heston & Smile Calibration

- **Garman-Kohlhagen**: $\frac{dS}{S}=(r_d-r_f)\,dt+\sigma_{\text{fx}}\,dW$, forward $F=S_0 P_f(0,T)/P_d(0,T)$; vanilla & digital cash/asset-or-nothing closed forms.
- **Heston**: $dv=\kappa_v(\theta_v-v)\,dt+\sigma_v\sqrt{v}\,dW_v$, $\langle dW_S,dW_v\rangle=\rho\,dt$ (Full Truncation Euler). Semi-analytical Albrecher (2007) Little Heston Trap + path-wise conditional Lewis (2001) with Black-Scholes control variate in `Portfolio`.
- **Two-Currency**: Couples domestic/foreign IR models with $S(t)$ via $3\times 3$ correlation; foreign rate carries domestic-measure quanto drift $-\rho_{f,S}\sigma_f\sigma_{\text{fx}}\,dt$.
- **RR/BF & Malz (1997)**: Wing vols $\sigma_{\text{call/put}}(\Delta)=\sigma_{\text{ATM}}+\text{BF}_\Delta\pm\tfrac12\text{RR}_\Delta$; 3-pt quadratic / 5-pt quartic Malz smile; Vega-weighted L-BFGS-B Heston fit.

### Credit, CSA & XVA

- **CIR Survival & CDS**: $Q(t)=A(t)\exp(-B(t)\lambda_0)$, par spread $K^* = \frac{\text{LGD}\sum_i(Q(t_{i-1})-Q(t_i))P(0,t_i)}{\sum_i Q(t_i)\tau_i P(0,t_i)}$.
- **CSA Balance**: $\tilde{C}=[\text{IA}+\max(\text{MTM}-H_{\text{recv}},0)]-\max(-\text{MTM}-H_{\text{post}},0)$, $C=\tilde{C}\,\mathbf{1}_{\{|\tilde{C}|\ge\text{MTA}\}}$; residual exposure $E^{\text{coll}}=\max(\text{MTM}-C,0)$.
- **XVA Ledger**: $\text{Total XVA} = \text{CVA} - \text{DVA} + \text{FVA} + \text{KVA} + \text{MVA} + \text{COLVA}$, where $\text{FVA}=\text{FCA}+\text{FBA}$ and $\text{COLVA}=\text{colva\_funding}+\text{colva\_remuneration}$ (using `reinvestment_rate_ann` when $>0$).

### Inflation & Forward AD

- **Jarrow-Yildirim**: 3-factor $(r_n, r_r, I)$ under $\mathbb{Q}_n$ with real-rate quanto drift $-\rho_{r,I}\sigma_r\sigma_I$; closed-form YoY convexity adjustment and $T$-forward log-CPI variance for Black CPI options.
- **Black Inflation**: $T$-forward CPI martingale $dF_I/F_I=\sigma_I\,dW_I^T$; par ZCIS $K_{\text{ZC}}=(P_r(0,T)/P_n(0,T))^{1/T}-1$.
- **Forward AD (`Dual2`)**: $\nabla f(u)=f'(u_v)\nabla u$, $\nabla^2 f(u)=f'(u_v)\nabla^2 u + f''(u_v)(\nabla u \otimes \nabla u)$, yielding exact gradients and full symmetric Hessians in one pass.

---

## Quick Start Examples

### 1. LGM European & Bermudan Swaption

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

euro = benchmark_price_swaption(
    lgm, expiry_yrs=1.0, swap_tenor_yrs=4.0, fixed_rate_ann=0.03, notional=1_000.0
)
berm = benchmark_price_bermudan_swaption(
    lgm,
    exercise_times_yrs=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
    swap_maturity_yrs=5.0,
    fixed_rate_ann=0.03,
    notional=1_000.0,
)
lsm = price_bermudan_swaption(
    lgm,
    exercise_times_yrs=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
    swap_maturity_yrs=5.0,
    fixed_rate_ann=0.03,
    notional=1_000.0,
    n_paths=20_000,
    random_type="sobol",
    seed=42,
)
print(f"Euro: {euro.price:.6f} | Berm Exact: {berm.price:.6f} | LSM: {lsm.price:.4f} ± {lsm.std_error:.4f}")
```

### 2. Multi-Asset Portfolio & CSA Collateralized XVA

```python
import numpy as np
from xvasim import (
    CSA,
    FXEuropeanOptionTrade,
    FXForwardTrade,
    GarmanKohlhagenFXModel,
    InterestRateSwapTrade,
    LGMModel,
    LGMParams,
    Portfolio,
    compute_portfolio_xva,
)

tenors_yrs = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
ir_model = LGMModel(
    LGMParams(
        kappa_ann=0.03,
        sigma_grid_yrs=np.array([5.0]),
        sigma_values_ann=np.array([0.008]),
        discount_curve_yrs=tenors_yrs,
        discount_factors=np.exp(-0.03 * tenors_yrs),
    )
)
fx_model = GarmanKohlhagenFXModel(
    spot_fx=1.20, fx_vol_ann=0.15, domestic_rate_ann=0.03, foreign_rate_ann=0.02
)

portfolio = Portfolio(
    portfolio_id="multi_asset_book",
    trades=[
        FXForwardTrade("fx_fwd", 1_000_000.0, strike_fx=1.22, maturity_yrs=3.0),
        FXEuropeanOptionTrade("fx_opt", 500_000.0, strike_fx=1.20, maturity_yrs=2.0, option_type="call"),
        InterestRateSwapTrade("irs_5y", 2_000_000.0, fixed_rate_ann=0.03, tenor_yrs=5.0, pay_freq_yrs=0.5),
    ],
    csa=CSA(threshold_recv=100_000.0, threshold_post=100_000.0, mta=25_000.0, reinvestment_rate_ann=0.015),
)

credit_tenors_yrs = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
cp_spreads = np.array([0.010, 0.012, 0.016, 0.020, 0.025])
ledger = compute_portfolio_xva(
    portfolio=portfolio,
    fx_model=fx_model,
    ir_model=ir_model,
    maturity_yrs=5.0,
    n_steps=10,
    counterparty_credit_spreads_ann=cp_spreads,
    own_credit_spreads_ann=cp_spreads * 0.6,
    credit_tenors_yrs=credit_tenors_yrs,
    n_paths=5_000,
    random_type="sobol",
    seed=42,
)
print({k: round(ledger[k], 2) for k in ("cva", "dva", "fva", "kva", "mva", "colva", "total_xva")})
```

### 3. FX Smile & Heston Calibration

```python
import numpy as np
from xvasim import HestonFXModel, calibrate_fx_model_to_rr_bf, malz_delta_smile

params = calibrate_fx_model_to_rr_bf(
    spot_fx=1.10,
    maturity_yrs=1.0,
    atm_vol_ann=0.10,
    rr_25_ann=-0.015,
    bf_25_ann=0.003,
    domestic_rate_ann=0.02,
    foreign_rate_ann=0.01,
    fixed_kappa=2.5,
    model_type="heston",
)
heston = HestonFXModel(params)
smile = malz_delta_smile(np.array([0.25, 0.50, 0.75]), 0.10, -0.015, 0.003)
print(f"Heston v0={heston.v_0:.5f}, rho={heston.rho:.4f}, Malz vols={smile}")
```

### 4. Forward-Mode Autodiff Greeks

```python
from xvasim import FXEuropeanOptionTrade, GarmanKohlhagenFXModel, OptionType, compute_greeks

model = GarmanKohlhagenFXModel(spot_fx=1.20, fx_vol_ann=0.15, domestic_rate_ann=0.03, foreign_rate_ann=0.01)
option = FXEuropeanOptionTrade("opt", notional=1_000_000.0, strike_fx=1.20, maturity_yrs=1.0, option_type=OptionType.CALL)

g = compute_greeks(option, model)
print(f"Price={g.price:,.2f} Delta={g.delta:,.2f} Gamma={g.gamma:,.2f} Vega={g.vega:,.2f} Vanna={g.vanna:,.2f} Volga={g.volga:,.2f}")
```

---

## Documentation Index

- [`AGENTS.md`](AGENTS.md) — Authoritative agent rules, quality gates, model contracts, and numerical invariants.
- [`docs/PROJECT_TRACKER.md`](docs/PROJECT_TRACKER.md) — Current snapshot, capability matrix, and milestones.
- [`docs/FIXES_AND_COVERAGE.md`](docs/FIXES_AND_COVERAGE.md) — Known behavior notes, changelog, and module coverage report.
- [`tests/external_benchmarks/README.md`](tests/external_benchmarks/README.md) — Literature and ORE/QuantLib external benchmark mapping.
