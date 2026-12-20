"""Model-agnostic analytical and Monte Carlo pricing engine for derivatives.

This module implements analytical and Monte Carlo derivative pricing for:
- Foreign exchange forwards, European currency options and binary (digital)
  options.
- Zero-coupon and year-on-year inflation swaps, inflation options / caps / floors.
- Single-currency fixed-for-floating Interest Rate Swaps (IRS).
- Single-period Forward Rate Agreements (FRA), European swaptions, interest
  rate caps / floors and STIR (short-term) rate futures.
- Single-name Credit Default Swaps (CDS) on any modular CreditModel.
- Multi-currency / Cross-Currency Swaps (XCCY) supporting fixed-for-floating,
  fixed-for-fixed, and floating-for-floating (basis) structures.

All pricing routines operate on abstract model interfaces
(:class:`~xvasim.models.base.InterestRateModel`,
:class:`~xvasim.models.base.FXModel`,
:class:`~xvasim.models.base.InflationModel`) while remaining compatible with
the canonical parameter dataclasses (:class:`LGMParams`,
:class:`GarmanKohlhagenFXParams`, :class:`HestonFXParams`,
:class:`TwoCurrencyFXParams`).

Public API
----------
- :class:`PricingResult` — result container supporting dictionary and attribute access.
- :class:`LGMParams` — single-currency calibrated LGM parameters (re-exported).
- :class:`OptionType` — enumeration of supported option types.
- :class:`SwapLegType` — enumeration of supported swap leg types.
- :func:`calibrate_ir_model_to_swaptions` — calibrate interest rate model ``σ(t)``
  to swaptions.
- :func:`price_foreign_exchange_forward` — price a currency forward.
- :func:`benchmark_price_foreign_exchange_forward` — closed-form forward price.
- :func:`price_foreign_exchange_option` — price a European currency option.
- :func:`benchmark_price_foreign_exchange_option` — analytical option benchmark.
- :func:`price_interest_rate_swap` — price single-currency IRS.
- :func:`benchmark_price_interest_rate_swap` — analytical IRS benchmark.
- :func:`price_forward_rate_agreement` — price a Forward Rate Agreement (FRA).
- :func:`benchmark_price_forward_rate_agreement` — analytical FRA benchmark.
- :func:`price_swaption` — price a European swaption.
- :func:`benchmark_price_swaption` — exact LGM swaption benchmark (1D
  kink-aware Gauss-Legendre on the conditional-discount integrand).
- :func:`price_cap_floor` — price an interest rate cap / floor.
- :func:`benchmark_price_cap_floor` — exact LGM cap / floor benchmark.
- :func:`price_stir_future` — price a STIR (short-term) rate future.
- :func:`benchmark_price_stir_future` — exact LGM STIR future benchmark.
- :func:`price_digital_option` — price a binary (digital) FX option.
- :func:`benchmark_price_digital_option` — analytical binary FX option benchmark.
- :func:`price_credit_default_swap` — price a single-name Credit Default Swap (CDS).
- :func:`benchmark_price_credit_default_swap` — analytical CDS benchmark.
- :func:`price_cross_currency_swap` — price cross-currency swap.
- :func:`benchmark_price_cross_currency_swap` — analytical XCCY benchmark.
- :func:`price_zero_coupon_inflation_swap` — price zero-coupon inflation swaps.
- :func:`benchmark_price_zero_coupon_inflation_swap` — analytical ZCIS benchmark.
- :func:`benchmark_price_year_on_year_inflation_swap` — analytical YoY swap benchmark.
- :func:`price_year_on_year_inflation_swap` — price year-on-year inflation swaps.
- :func:`price_consumer_price_index_option` — price European CPI index options
  and inflation caps / floors.
- :func:`benchmark_price_consumer_price_index_option` — analytical CPI option
  benchmark.

Units & Conventions
-------------------
- Time / tenor in **years** (suffix ``_yrs``).
- Rates / vols as **annualised decimals** (suffix ``_ann``).
"""

from __future__ import annotations

import enum
import itertools
import typing

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import norm

from .models.base import (
    CreditModel,
    FXModel,
    InflationModel,
    InterestRateModel,
)
from .models.credit.cir import CIRHazardRateModel, CIRHazardRateParams
from .models.fx.garman_kohlhagen import (
    GarmanKohlhagenFXModel,
    GarmanKohlhagenFXParams,
)
from .models.fx.heston import (
    HestonFXModel,
    HestonFXParams,
    convert_rr_bf_to_strikes_and_vols,
    malz_delta_smile,
)
from .models.fx.two_currency import TwoCurrencyFXModel
from .models.inflation.black_inflation import BlackInflationModel
from .models.inflation.jarrow_yildirim import JarrowYildirimModel
from .models.ir.hull_white import HullWhite1FModel
from .models.ir.lgm import LGMModel, LGMParams
from .qmc import RandomSequenceType, generate_normal_draws

__all__ = [
    "LGMParams",
    "OptionType",
    "PricingResult",
    "SwapLegType",
    "benchmark_price_bermudan_swaption",
    "benchmark_price_cap_floor",
    "benchmark_price_consumer_price_index_option",
    "benchmark_price_credit_default_swap",
    "benchmark_price_cross_currency_swap",
    "benchmark_price_digital_option",
    "benchmark_price_foreign_exchange_forward",
    "benchmark_price_foreign_exchange_option",
    "benchmark_price_forward_rate_agreement",
    "benchmark_price_interest_rate_swap",
    "benchmark_price_stir_future",
    "benchmark_price_swaption",
    "benchmark_price_year_on_year_inflation_swap",
    "benchmark_price_zero_coupon_inflation_swap",
    "calibrate_fx_model_to_rr_bf",
    "calibrate_ir_model_to_swaptions",
    "convert_rr_bf_to_strikes_and_vols",
    "malz_delta_smile",
    "price_bermudan_swaption",
    "price_cap_floor",
    "price_consumer_price_index_option",
    "price_credit_default_swap",
    "price_cross_currency_swap",
    "price_digital_option",
    "price_foreign_exchange_forward",
    "price_foreign_exchange_option",
    "price_forward_rate_agreement",
    "price_interest_rate_swap",
    "price_stir_future",
    "price_swaption",
    "price_year_on_year_inflation_swap",
    "price_zero_coupon_inflation_swap",
]


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class OptionType(enum.Enum):
    """Supported option payoff types.

    Members:
        CALL: European call — payoff ``N × max(S(T) − K, 0)``.
        PUT: European put — payoff ``N × max(K − S(T), 0)``.
    """

    CALL = "call"
    PUT = "put"


class SwapLegType(enum.Enum):
    """Supported leg types for interest rate and cross-currency swaps.

    Members:
        FIXED: Fixed-rate coupon leg.
        FLOATING: Floating-rate coupon leg (e.g. forward Ibor/Libor/SOFR).
    """

    FIXED = "fixed"
    FLOATING = "floating"


# ---------------------------------------------------------------------------
# Result Containers
# ---------------------------------------------------------------------------


class PricingResult(dict[str, typing.Any]):
    """Production derivative pricing result container with dict and attribute access.

    Supports:
    - Standard dict indexing: ``res["price"]``, ``res["std_error"]``
    - Direct attribute access: ``res.price``, ``res.std_error``,
      ``res.analytical_benchmark_price``
    - Formatted string representation for interactive REPL & logging
    """

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)

    def __getattr__(self, name: str) -> typing.Any:
        if name in self:
            return self[name]
        msg = f"'{self.__class__.__name__}' object has no attribute {name!r}"
        raise AttributeError(msg)

    def __setattr__(self, name: str, value: typing.Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        if name in self:
            del self[name]
        else:
            msg = f"'{self.__class__.__name__}' object has no attribute {name!r}"
            raise AttributeError(msg)

    @property
    def price(self) -> float:
        """The computed derivative price / PV."""
        return float(self["price"])

    @property
    def std_error(self) -> float | None:
        """Monte Carlo standard error if computed, else None."""
        val = self.get("std_error")
        return float(val) if val is not None else None

    @property
    def analytical_benchmark_price(self) -> float | None:
        """Analytical benchmark price if available, else None."""
        val = self.get("analytical_benchmark_price")
        return float(val) if val is not None else None

    def __repr__(self) -> str:
        items = []
        for k, v in self.items():
            if isinstance(v, float):
                items.append(f"{k}={v:,.6g}")
            elif isinstance(v, np.ndarray):
                items.append(f"{k}=ndarray(shape={v.shape})")
            else:
                items.append(f"{k}={v!r}")
        return f"PricingResult({', '.join(items)})"


# ---------------------------------------------------------------------------
# Internal Model Resolution Helpers
# ---------------------------------------------------------------------------


def _resolve_fx_model(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> FXModel:
    """Resolve an FXModel or convert an FX parameter dataclass."""
    target = model if model is not None else params
    if target is None:
        raise ValueError("Must provide 'model' (or 'params').")
    if isinstance(target, FXModel):
        return target
    elif isinstance(target, GarmanKohlhagenFXParams):
        return GarmanKohlhagenFXModel.from_params(target)
    elif isinstance(target, HestonFXParams):
        return HestonFXModel.from_params(target)
    else:
        msg = (
            f"model must be FXModel or FX parameters dataclass, "
            f"got {type(target).__name__}"
        )
        raise TypeError(msg)


def _get_ir_model(model: InterestRateModel | LGMParams) -> InterestRateModel:
    """Wrap LGMParams in LGMModel if necessary."""
    if isinstance(model, InterestRateModel):
        return model
    elif isinstance(model, LGMParams):
        return LGMModel(model)
    else:
        msg = (
            f"model must be an InterestRateModel or LGMParams, "
            f"got {type(model).__name__}"
        )
        raise TypeError(msg)


# ---------------------------------------------------------------------------
# LGM helper functions (Retained for backwards compatibility)
# ---------------------------------------------------------------------------


def _compute_h_function(t: np.ndarray | float, kappa: float) -> np.ndarray:
    r"""Compute the LGM *H*-function.

    .. math::
        H(t) = \frac{1 - e^{-\kappa\,t}}{\kappa}

    For ``κ ≈ 0`` the limit ``H(t) → t`` is used to avoid division by zero.

    Args:
        t: Time(s) in years (scalar or array).
        kappa: Mean-reversion speed (annualised).

    Returns:
        Array of ``H`` values with the same shape as *t*.
    """
    t = np.asarray(t, dtype=np.float64)
    if abs(kappa) < 1e-12:
        return t.copy()
    return (1.0 - np.exp(-kappa * t)) / kappa


def _compute_zeta(
    t: float,
    sigma_grid_yrs: np.ndarray,
    sigma_values_ann: np.ndarray,
    kappa: float,
) -> float:
    r"""Compute the LGM accumulated variance ζ(t).

    .. math::
        \zeta(t) = \int_0^t \sigma(s)^2\, e^{-2\kappa(t-s)}\, ds

    evaluated analytically on each piecewise-constant segment.

    Args:
        t: Evaluation time (years, scalar).
        sigma_grid_yrs: Breakpoints of the piecewise-constant σ function.
        sigma_values_ann: Volatility values on each segment.
        kappa: Mean-reversion speed.

    Returns:
        ζ(t) as a float.
    """
    if t <= 0.0:
        return 0.0

    zeta = 0.0
    s_start = 0.0
    for i in range(len(sigma_grid_yrs)):
        s_end = min(float(sigma_grid_yrs[i]), t)
        if s_start >= t:
            break
        sig = float(sigma_values_ann[i])
        ds = s_end - s_start
        if ds <= 0.0:
            s_start = s_end
            continue

        if abs(kappa) < 1e-12:
            zeta += sig * sig * ds
        else:
            zeta += (sig * sig / (2.0 * kappa)) * (
                np.exp(-2.0 * kappa * (t - s_end))
                - np.exp(-2.0 * kappa * (t - s_start))
            )
        s_start = s_end

    return float(zeta)


def _interpolate_discount_factor(
    t: np.ndarray | float,
    curve_yrs: np.ndarray,
    curve_dfs: np.ndarray,
) -> np.ndarray:
    """Log-linearly interpolate (and flat-extrapolate) a discount curve.

    Args:
        t: Query time(s) in years.
        curve_yrs: Tenor pillar points of the curve (years).
        curve_dfs: Corresponding discount factors.

    Returns:
        Interpolated discount factor(s) with the same shape as *t*.
    """
    t = np.asarray(t, dtype=np.float64)
    log_dfs = np.log(np.maximum(curve_dfs, 1e-18))
    interp_log = np.interp(t, curve_yrs, log_dfs)
    return np.exp(interp_log)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Interest rate swaption calibration & normal pricing
# ---------------------------------------------------------------------------


def _swaption_price_normal(
    expiry_yrs: float,
    swap_tenor_yrs: float,
    market_normal_vol_ann: float,
    kappa: float,
    sigma_grid_yrs: np.ndarray,
    sigma_values_ann: np.ndarray,
    curve_yrs: np.ndarray,
    curve_dfs: np.ndarray,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
) -> tuple[float, float]:
    """Compute the model swaption price and the market swaption price.

    Both are expressed as *normal (Bachelier)* prices. For LGM-based interest
    rate models, the normal vol for a co-terminal swaption is approximated by
    the *annuity-weighted* H-function dispersion:

    .. math::
        V_{\\text{lgm}}^2 = \\frac{\\zeta(T_0)}{T_0}
            \\left(\\frac{\\sum_i \\tau_i P(0,T_i) H(T_i)}{A_0}\\right)^2

    where *A₀* is the forward annuity and *τᵢ* are the year-fractions of the
    underlying swap payments.

    Args:
        expiry_yrs: Swaption expiry in years.
        swap_tenor_yrs: Underlying swap tenor in years.
        market_normal_vol_ann: Market-observed normal (Bachelier) volatility
            (annualised, e.g. 0.0050 for 50 bp/yr).
        kappa: Model mean reversion.
        sigma_grid_yrs: Current volatility breakpoints.
        sigma_values_ann: Current piecewise-constant volatilities.
        curve_yrs: Discount curve tenors.
        curve_dfs: Discount curve discount factors.
        fixed_rate_ann: Fixed rate of the underlying swap (annualised).
        pay_freq_yrs: Payment frequency of the fixed leg in years
            (default 0.5 = semi-annual).

    Returns:
        ``(model_price, market_price)`` — both expressed as receiver
        swaption price (per unit notional) under Bachelier's formula.
    """
    n_periods = max(1, round(swap_tenor_yrs / pay_freq_yrs))
    actual_freq = swap_tenor_yrs / n_periods
    payment_times = np.array(
        [expiry_yrs + actual_freq * (k + 1) for k in range(n_periods)]
    )

    dfs = _interpolate_discount_factor(payment_times, curve_yrs, curve_dfs)
    annuity = float(np.sum(actual_freq * dfs))
    h_vals = _compute_h_function(payment_times, kappa)

    zeta = _compute_zeta(expiry_yrs, sigma_grid_yrs, sigma_values_ann, kappa)
    h_expiry = float(_compute_h_function(expiry_yrs, kappa))
    delta_h = h_vals - h_expiry

    weighted_delta_h = float(np.sum(actual_freq * dfs * delta_h)) / annuity

    model_normal_var = zeta * weighted_delta_h**2
    model_normal_vol = np.sqrt(max(model_normal_var / expiry_yrs, 0.0))

    sqrt_t = np.sqrt(expiry_yrs)
    phi_0 = 1.0 / np.sqrt(2.0 * np.pi)

    model_price = annuity * model_normal_vol * sqrt_t * phi_0
    market_price = annuity * market_normal_vol_ann * sqrt_t * phi_0

    return float(model_price), float(market_price)


def calibrate_ir_model_to_swaptions(
    swaption_expiries_yrs: np.ndarray,
    swap_tenors_yrs: np.ndarray,
    market_normal_vols_ann: np.ndarray,
    curve_yrs: np.ndarray,
    curve_dfs: np.ndarray,
    fixed_rates_ann: np.ndarray,
    kappa_ann: float = 0.03,
    pay_freq_yrs: float = 0.5,
    model_type: str = "lgm",
) -> LGMParams:
    """Calibrate an interest rate model volatility structure to a set of swaptions.

    For LGM models, the calibration proceeds *bootstrapping style*: for each
    swaption (ordered by expiry), a root-finding step determines the
    piecewise-constant volatility on the interval ending at that expiry, so that
    the model price matches the market price.

    Args:
        swaption_expiries_yrs: 1-D array of swaption expiry times (years),
            sorted ascending.
        swap_tenors_yrs: 1-D array of underlying swap tenors (years),
            one per swaption.
        market_normal_vols_ann: 1-D array of market normal (Bachelier)
            volatilities (annualised).
        curve_yrs: Discount-curve tenors (years).
        curve_dfs: Discount factors on the curve.
        fixed_rates_ann: 1-D array of fixed rates (annualised) of each
            underlying swap (usually set to the ATM forward swap rate).
        kappa_ann: Mean-reversion speed (annualised). Default 0.03.
        pay_freq_yrs: Fixed-leg payment frequency in years. Default 0.5.
        model_type: Interest rate model category (default ``"lgm"``).

    Returns:
        A calibrated model parameters instance (e.g. :class:`LGMParams`).

    Raises:
        ValueError: If an unsupported *model_type* is supplied.
        RuntimeError: If any single-expiry root-finding fails.
    """
    model_key = model_type.strip().lower()
    if model_key not in ("lgm", "linear_gauss_markov"):
        msg = (
            f"Swaption calibration currently supports 'lgm', "
            f"got model_type='{model_type}'"
        )
        raise ValueError(msg)

    n = len(swaption_expiries_yrs)
    sigma_grid = np.array(swaption_expiries_yrs, dtype=np.float64)
    sigma_vals = np.zeros(n, dtype=np.float64)

    for i in range(n):
        partial_grid = sigma_grid[: i + 1]

        def _price_diff(
            sigma_i: float,
            idx: int = i,
            grid: np.ndarray = partial_grid,
        ) -> float:
            partial_vals = sigma_vals[: idx + 1].copy()
            partial_vals[idx] = sigma_i
            model_p, market_p = _swaption_price_normal(
                expiry_yrs=float(swaption_expiries_yrs[idx]),
                swap_tenor_yrs=float(swap_tenors_yrs[idx]),
                market_normal_vol_ann=float(market_normal_vols_ann[idx]),
                kappa=kappa_ann,
                sigma_grid_yrs=grid,
                sigma_values_ann=partial_vals,
                curve_yrs=curve_yrs,
                curve_dfs=curve_dfs,
                fixed_rate_ann=float(fixed_rates_ann[idx]),
                pay_freq_yrs=pay_freq_yrs,
            )
            return model_p - market_p

        try:
            sigma_vals[i] = brentq(_price_diff, 1e-6, 2.0, xtol=1e-12)
        except ValueError as exc:
            msg = (
                f"LGM calibration failed at expiry "
                f"{swaption_expiries_yrs[i]:.4f}y: {exc}"
            )
            raise RuntimeError(msg) from exc

    return LGMParams(
        kappa_ann=kappa_ann,
        sigma_grid_yrs=sigma_grid,
        sigma_values_ann=sigma_vals,
        discount_curve_yrs=np.array(curve_yrs, dtype=np.float64),
        discount_factors=np.array(curve_dfs, dtype=np.float64),
    )


def calibrate_fx_model_to_rr_bf(
    spot_fx: float,
    maturity_yrs: float | np.ndarray | typing.Sequence[float],
    atm_vol_ann: float | np.ndarray | typing.Sequence[float],
    rr_25_ann: float | np.ndarray | typing.Sequence[float],
    bf_25_ann: float | np.ndarray | typing.Sequence[float],
    rr_10_ann: float | np.ndarray | typing.Sequence[float] | None = None,
    bf_10_ann: float | np.ndarray | typing.Sequence[float] | None = None,
    domestic_rate_ann: float = 0.0,
    foreign_rate_ann: float = 0.0,
    discount_curve_domestic_yrs: np.ndarray | None = None,
    discount_factors_domestic: np.ndarray | None = None,
    discount_curve_foreign_yrs: np.ndarray | None = None,
    discount_factors_foreign: np.ndarray | None = None,
    fixed_kappa: float | None = None,
    initial_params: HestonFXParams | None = None,
    delta_type: str = "forward",
    atm_convention: str = "atm_forward",
    max_iter: int = 100,
    model_type: str = "heston",
) -> HestonFXParams | GarmanKohlhagenFXParams:
    """Calibrate an FX model to Risk Reversal and Butterfly option quotes.

    Dispatches to model-specific calibration routines based on ``model_type``:
    - ``"heston"`` / ``"heston_fx"``: Fits Heston stochastic volatility parameters
      (v_0, theta, sigma_v, rho, and optionally kappa) using
      :meth:`~xvasim.models.fx.heston.HestonFXModel.calibrate_to_rr_bf`.
    - ``"garman_kohlhagen"`` / ``"black_scholes"`` / ``"gbm"``: Sets flat ATM
      volatility.

    Args:
        spot_fx: Current spot FX exchange rate (domestic per unit foreign).
        maturity_yrs: Option maturity or array of maturities in years.
        atm_vol_ann: ATM volatility or array of ATM volatilities (annualised).
        rr_25_ann: 25-delta Risk Reversal quote or array of quotes.
        bf_25_ann: 25-delta Butterfly quote or array of quotes.
        rr_10_ann: Optional 10-delta Risk Reversal quote or array of quotes.
        bf_10_ann: Optional 10-delta Butterfly quote or array of quotes.
        domestic_rate_ann: Constant domestic interest rate.
        foreign_rate_ann: Constant foreign interest rate.
        discount_curve_domestic_yrs: Optional domestic curve pillar tenors.
        discount_factors_domestic: Optional domestic discount factors.
        discount_curve_foreign_yrs: Optional foreign curve pillar tenors.
        discount_factors_foreign: Optional foreign discount factors.
        fixed_kappa: Optional fixed mean-reversion speed (Heston only).
        initial_params: Optional initial guess for Heston parameters.
        delta_type: Delta convention: 'forward' (default) or 'spot'.
        atm_convention: ATM convention: 'atm_forward' (default) or 'dns'.
        max_iter: Maximum number of optimization iterations.
        model_type: FX model category (default: ``"heston"``).

    Returns:
        Calibrated parameter container
        (:class:`~xvasim.models.fx.heston.HestonFXParams` or
        :class:`~xvasim.models.fx.garman_kohlhagen.GarmanKohlhagenFXParams`).

    Raises:
        ValueError: If an unsupported ``model_type`` is specified or inputs
            are invalid.
        RuntimeError: If optimization fails to converge.
    """
    key = model_type.strip().lower()
    if key in ("heston", "heston_fx"):
        model = HestonFXModel.calibrate_to_rr_bf(
            spot_fx=spot_fx,
            maturity_yrs=maturity_yrs,
            atm_vol_ann=atm_vol_ann,
            rr_25_ann=rr_25_ann,
            bf_25_ann=bf_25_ann,
            rr_10_ann=rr_10_ann,
            bf_10_ann=bf_10_ann,
            domestic_rate_ann=domestic_rate_ann,
            foreign_rate_ann=foreign_rate_ann,
            discount_curve_domestic_yrs=discount_curve_domestic_yrs,
            discount_factors_domestic=discount_factors_domestic,
            discount_curve_foreign_yrs=discount_curve_foreign_yrs,
            discount_factors_foreign=discount_factors_foreign,
            fixed_kappa=fixed_kappa,
            initial_params=initial_params,
            delta_type=delta_type,
            atm_convention=atm_convention,
            max_iter=max_iter,
        )
        return model.params
    if key in ("garman_kohlhagen", "black_scholes", "gbm"):
        vols = np.asarray(atm_vol_ann, dtype=np.float64)
        mean_vol = float(np.mean(vols))
        return GarmanKohlhagenFXParams(
            spot_fx=spot_fx,
            fx_vol_ann=mean_vol,
            domestic_rate_ann=domestic_rate_ann,
            foreign_rate_ann=foreign_rate_ann,
            discount_curve_domestic_yrs=discount_curve_domestic_yrs,
            discount_factors_domestic=discount_factors_domestic,
            discount_curve_foreign_yrs=discount_curve_foreign_yrs,
            discount_factors_foreign=discount_factors_foreign,
        )
    msg = (
        f"Unsupported model_type='{model_type}'. Supported models are "
        f"'heston' and 'garman_kohlhagen'."
    )
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Monte Carlo simulation helpers (Retained for backwards compatibility)
# ---------------------------------------------------------------------------


def _discount_path(
    lgm: LGMParams,
    x_state: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Compute path-wise discount factors D(0, tᵢ) under LGM.

    Args:
        lgm: Single-currency LGM parameters.
        x_state: State variable paths, shape ``(n_paths, n_steps + 1)``.
        times: Time grid, shape ``(n_steps + 1,)``.

    Returns:
        Array of discount factors ``D(0, tᵢ)`` with same shape as *x_state*.
    """
    return LGMModel(lgm).discount_path(times, x_state)


def _instantaneous_forward(
    t: float,
    curve_yrs: np.ndarray,
    curve_dfs: np.ndarray,
) -> float:
    """Approximate the instantaneous forward rate f(0, t) from the curve.

    Uses a finite-difference bump of 1 day (≈ 1/365.25 yr).
    """
    bump = 1.0 / 365.25
    t_lo = max(t - bump / 2.0, 0.0)
    t_hi = t + bump / 2.0
    df_lo = float(_interpolate_discount_factor(t_lo, curve_yrs, curve_dfs))
    df_hi = float(_interpolate_discount_factor(t_hi, curve_yrs, curve_dfs))
    return float(-np.log(df_hi / max(df_lo, 1e-18)) / (t_hi - t_lo))


# ---------------------------------------------------------------------------
# Public pricing functions: Foreign Exchange (FX)
# ---------------------------------------------------------------------------


def benchmark_price_foreign_exchange_forward(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    """Analytical benchmark pricing for currency forwards via Covered Interest Parity.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Forward strike (domestic per foreign).
        maturity_yrs: Maturity in years.
        notional: Notional amount in foreign currency.
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` with ``"price"``, ``"forward_fx"``, ``"domestic_df"``,
        and ``"foreign_df"``.
    """
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        df_d = float(
            fx_model.domestic_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        df_f = float(
            fx_model.foreign_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        spot = fx_model.spot_fx
    elif hasattr(fx_model, "domestic_discount_factor") and hasattr(
        fx_model, "foreign_discount_factor"
    ):
        df_d = float(fx_model.domestic_discount_factor(maturity_yrs))
        df_f = float(fx_model.foreign_discount_factor(maturity_yrs))
        spot = float(getattr(fx_model, "spot_fx", 1.0))
    else:
        df_d = 1.0
        df_f = 1.0
        spot = float(getattr(fx_model, "spot_fx", 1.0))

    fwd_fx = spot * (df_f / max(df_d, 1e-18))
    price = notional * (fwd_fx - strike) * df_d
    return PricingResult(
        price=price,
        forward_fx=fwd_fx,
        domestic_df=df_d,
        foreign_df=df_f,
    )

def price_foreign_exchange_forward(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: int | None = 42,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    """Price a currency forward via Monte Carlo under any modular FX model.

    The forward buyer receives ``N × (S(T) − K)`` at maturity *T*, discounted
    to today using the domestic bank account.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Forward strike (domestic per foreign).
        maturity_yrs: Maturity in years.
        notional: Notional amount in foreign currency.
        n_paths: Number of Monte Carlo paths.
        n_steps: Number of simulation time steps.
        seed: Random seed (``None`` for non-deterministic).
        random_type: Sequence type (:class:`RandomSequenceType` or str).
        scramble: If True, applies scrambling to QMC sequences.
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` with keys:

        - ``"price"`` — MC forward value (domestic currency).
        - ``"std_error"`` — standard error of the MC estimate.
        - ``"analytical_benchmark_price"`` — exact analytical benchmark price.
        - ``"fx_terminal"`` — 1-D array of terminal FX rates.
    """
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        times, x_dom, _x_for, fx_paths = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        s_t = fx_paths[:, -1]
        dom_df = fx_model.domestic_ir_model.discount_path(times, x_dom)
        df_t = dom_df[:, -1]
    else:
        sim_res = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        fx_paths = sim_res[-1] if isinstance(sim_res, tuple) else sim_res
        s_t = fx_paths[:, -1]
        if hasattr(fx_model, "domestic_discount_factor"):
            df_val = float(fx_model.domestic_discount_factor(maturity_yrs))
            df_t = np.full(n_paths, df_val, dtype=np.float64)
        else:
            df_t = np.ones(n_paths, dtype=np.float64)

    payoff = notional * (s_t - strike) * df_t
    price = float(np.mean(payoff))
    std_error = float(np.std(payoff) / np.sqrt(n_paths))

    ana_res = benchmark_price_foreign_exchange_forward(
        model=fx_model,
        strike=strike,
        maturity_yrs=maturity_yrs,
        notional=notional,
    )

    return PricingResult(
        price=price,
        std_error=std_error,
        analytical_benchmark_price=ana_res["price"],
        fx_terminal=s_t,
    )

def benchmark_price_foreign_exchange_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Analytical benchmark pricing for European currency options.

    Supports analytical closed-form evaluation under any FX model with analytical
    pricing capabilities (e.g. Garman-Kohlhagen, Heston semi-analytical, or
    Two-Currency lognormal spot diffusion).

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional in foreign currency.
        option_type: :class:`OptionType` member or string (``'call'`` / ``'put'``).
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` containing benchmark ``"price"`` and diagnostics.
    """
    if isinstance(option_type, str):
        try:
            resolved = OptionType(option_type.strip().lower())
        except ValueError:
            msg = (
                f"option_type must be OptionType.CALL, OptionType.PUT, "
                f"'call', or 'put', got {option_type!r}"
            )
            raise ValueError(msg) from None
    elif isinstance(option_type, OptionType):
        resolved = option_type
    else:
        msg = (
            f"option_type must be an OptionType or str, "
            f"got {type(option_type).__name__}"
        )
        raise TypeError(msg)

    is_call = resolved is OptionType.CALL
    fx_model = _resolve_fx_model(model=model, params=params)

    if hasattr(fx_model, "closed_form_option_price"):
        opt_str = (
            resolved.value
            if isinstance(resolved, OptionType)
            else str(resolved).lower()
        )
        res_val = fx_model.closed_form_option_price(
            strike=strike,
            maturity_yrs=maturity_yrs,
            option_type=opt_str,
            notional=notional,
        )
        return PricingResult(price=float(res_val))

    if isinstance(fx_model, TwoCurrencyFXModel):
        df_d = float(
            fx_model.domestic_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        df_f = float(
            fx_model.foreign_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        spot = fx_model.spot_fx
        vol = fx_model.fx_vol_ann

        fwd_fx = spot * (df_f / max(df_d, 1e-18))
        total_std = vol * np.sqrt(maturity_yrs)
        if total_std < 1e-12:
            intrinsic = (
                max(fwd_fx - strike, 0.0) if is_call else max(strike - fwd_fx, 0.0)
            )
            return PricingResult(
                price=notional * df_d * intrinsic,
                forward_fx=fwd_fx,
            )

        d1 = (np.log(fwd_fx / strike) + 0.5 * vol * vol * maturity_yrs) / total_std
        d2 = d1 - total_std
        if is_call:
            pv = (
                notional
                * df_d
                * (fwd_fx * float(norm.cdf(d1)) - strike * float(norm.cdf(d2)))
            )
        else:
            pv = (
                notional
                * df_d
                * (strike * float(norm.cdf(-d2)) - fwd_fx * float(norm.cdf(-d1)))
            )

        return PricingResult(price=pv, forward_fx=fwd_fx)

    msg = f"Analytical benchmark not supported for {type(fx_model).__name__}"
    raise TypeError(msg)

def price_foreign_exchange_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: int | None = 42,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Price a European currency option via Monte Carlo under any modular FX model.

    Payoffs:

    - **Call**: :math:`N \times \max(S(T) - K,\; 0)`
    - **Put**: :math:`N \times \max(K - S(T),\; 0)`

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional in foreign currency.
        option_type: :class:`OptionType` member or equivalent string
            (``"call"`` / ``"put"``). Strings are accepted for
            backwards compatibility and are resolved case-insensitively.
        n_paths: Number of Monte Carlo paths.
        n_steps: Number of simulation time steps.
        seed: Random seed.
        random_type: Random sequence type (:class:`RandomSequenceType` or str).
        scramble: If True, applies scrambling to QMC sequences.
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` with keys:

        - ``"price"`` — MC option premium (domestic currency).
        - ``"std_error"`` — standard error of the MC estimate.
        - ``"analytical_benchmark_price"`` — exact analytical benchmark price.
        - ``"fx_terminal"`` — 1-D array of terminal FX rates.

    Raises:
        ValueError: If *option_type* is not a valid
            :class:`OptionType` member or recognised string.
    """
    if isinstance(option_type, str):
        try:
            resolved = OptionType(option_type.strip().lower())
        except ValueError:
            msg = (
                f"option_type must be OptionType.CALL, OptionType.PUT, "
                f"'call', or 'put', got {option_type!r}"
            )
            raise ValueError(msg) from None
    elif isinstance(option_type, OptionType):
        resolved = option_type
    else:
        msg = (
            f"option_type must be an OptionType or str, "
            f"got {type(option_type).__name__}"
        )
        raise TypeError(msg)

    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        times, x_dom, _x_for, fx_paths = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        s_t = fx_paths[:, -1]
        dom_df = fx_model.domestic_ir_model.discount_path(times, x_dom)
        df_t = dom_df[:, -1]
    else:
        sim_res = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        fx_paths = sim_res[-1] if isinstance(sim_res, tuple) else sim_res
        s_t = fx_paths[:, -1]
        if hasattr(fx_model, "domestic_discount_factor"):
            df_val = float(fx_model.domestic_discount_factor(maturity_yrs))
            df_t = np.full(n_paths, df_val, dtype=np.float64)
        else:
            df_t = np.ones(n_paths, dtype=np.float64)

    if resolved is OptionType.CALL:
        intrinsic = np.maximum(s_t - strike, 0.0)
    else:
        intrinsic = np.maximum(strike - s_t, 0.0)

    payoff = notional * intrinsic * df_t
    price = float(np.mean(payoff))
    std_error = float(np.std(payoff) / np.sqrt(n_paths))

    try:
        ana_res = benchmark_price_foreign_exchange_option(
            model=fx_model,
            strike=strike,
            maturity_yrs=maturity_yrs,
            notional=notional,
            option_type=resolved,
        )
        ana_price: float | None = ana_res["price"]
    except (TypeError, NotImplementedError):
        ana_price = None

    res_dict: dict[str, float | np.ndarray] = {
        "price": price,
        "std_error": std_error,
        "fx_terminal": s_t,
    }
    if ana_price is not None:
        res_dict["analytical_benchmark_price"] = ana_price

    return PricingResult(res_dict)


def benchmark_price_digital_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    payoff_type: str = "cash",
    cash_amount: float = 1.0,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Analytical benchmark pricing for a binary (digital) FX option.

    Supported payoff types:

    - **cash** (cash-or-nothing): pays :math:`N \times \texttt{cash\_amount}`
      in domestic currency when the option terminates in the money.
    - **asset** (asset-or-nothing): delivers :math:`N \times S(T)` in
      domestic currency when the option terminates in the money.

    Under the lognormal (Garman-Kohlhagen / single-factor Two-Currency)
    model the binary prices are

    .. math::
        V_{cash}  = N\,c\,P_d(0,T)\,\Phi(\omega d_2)
        V_{asset} = N\,P_d(0,T)\,F(0,T)\,\Phi(\omega d_1)

    with :math:`\omega = +1` for calls and :math:`-1` for puts, forward
    :math:`F(0,T) = S_0 P_f(0,T)/P_d(0,T)` and
    :math:`d_{1,2} = \bigl(\ln(F/K) \pm \tfrac{1}{2}\sigma^2 T\bigr)/(\sigma\sqrt{T})`.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter
            dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional (for cash binaries, number of units of
            ``cash_amount``; for asset binaries, notional in foreign currency).
        option_type: :class:`OptionType` member or string (``'call'`` /
            ``'put'``).
        payoff_type: Either ``'cash'`` (cash-or-nothing) or ``'asset'``
            (asset-or-nothing).
        cash_amount: Fixed cash payout per notional unit paid at expiry of a
            cash-or-nothing binary.
        params: Alternative to *model*: a supported parameter dataclass.

    Returns:
        :class:`PricingResult` containing ``price`` and diagnostics
        (``forward_fx``, ``d1``, ``d2``).

    Raises:
        TypeError: If the resolved model has no analytical binary format.
        ValueError: If *payoff_type* or *option_type* is invalid.
    """
    is_call = _resolve_option_type(option_type)
    is_cash = _resolve_payoff_type(payoff_type)
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        df_d = float(
            fx_model.domestic_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        df_f = float(
            fx_model.foreign_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        fwd_fx = fx_model.spot_fx * (df_f / max(df_d, 1e-18))
        vol = fx_model.fx_vol_ann
    elif hasattr(fx_model, "forward_rate") and hasattr(
        fx_model, "domestic_discount_factor"
    ) and hasattr(fx_model, "fx_vol_ann"):
        df_d = float(fx_model.domestic_discount_factor(maturity_yrs))
        fwd_fx = float(fx_model.forward_rate(maturity_yrs))
        vol = float(fx_model.fx_vol_ann)
    else:
        msg = (
            f"Analytical digital benchmark not supported for "
            f"{type(fx_model).__name__}"
        )
        raise TypeError(msg)

    total_std = vol * np.sqrt(maturity_yrs)
    if total_std < 1e-12:
        exercised = float(fwd_fx > strike) if is_call else float(fwd_fx < strike)
        if exercised < 0.5:
            return PricingResult(
                price=0.0,
                forward_fx=fwd_fx,
                payoff_type=payoff_type,
            )
        if is_cash:
            value = notional * cash_amount * df_d
        else:
            value = notional * df_d * fwd_fx
        return PricingResult(
            price=value,
            forward_fx=fwd_fx,
            payoff_type=payoff_type,
        )

    d1 = (np.log(fwd_fx / strike) + 0.5 * vol * vol * maturity_yrs) / total_std
    d2 = d1 - total_std
    if is_cash:
        prob = float(norm.cdf(d2) if is_call else norm.cdf(-d2))
        value = notional * cash_amount * df_d * prob
    else:
        prob = float(norm.cdf(d1) if is_call else norm.cdf(-d1))
        value = notional * df_d * fwd_fx * prob

    return PricingResult(
        price=value,
        forward_fx=fwd_fx,
        d1=float(d1),
        d2=float(d2),
        payoff_type=payoff_type,
    )


def price_digital_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    payoff_type: str = "cash",
    cash_amount: float = 1.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: int | None = 42,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Price a binary (digital) FX option via Monte Carlo under any FX model.

    Payoffs (paid at :math:`T`):

    - **Cash-or-nothing** (call): :math:`N \times \texttt{cash\_amount} \times
      \mathbf{1}\{S(T) > K\}`.
    - **Asset-or-nothing** (call): :math:`N \times S(T) \times
      \mathbf{1}\{S(T) > K\}`.
    - Puts use the complementary exercise events :math:`\{S(T) < K\}`.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter
            dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional (units of ``cash_amount`` for cash binaries,
            foreign-currency notional for asset binaries).
        option_type: :class:`OptionType` member or string (``'call'`` /
            ``'put'``).
        payoff_type: Either ``'cash'`` (cash-or-nothing) or ``'asset'``
            (asset-or-nothing).
        cash_amount: Fixed cash payout per notional unit paid at expiry.
        n_paths: Number of Monte Carlo paths.
        n_steps: Number of simulation time steps.
        seed: Random seed.
        random_type: Random sequence type (:class:`RandomSequenceType` or str).
        scramble: If True, applies scrambling to QMC sequences.
        params: Alternative to *model*: a supported parameter dataclass.

    Returns:
        :class:`PricingResult` with ``price``, ``std_error``,
        ``fx_terminal`` and (where available) ``analytical_benchmark_price``.

    Raises:
        ValueError: If *payoff_type* or *option_type* is invalid.
    """
    is_call = _resolve_option_type(option_type)
    is_cash = _resolve_payoff_type(payoff_type)
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        times, x_dom, _x_for, fx_paths = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        s_t = fx_paths[:, -1]
        dom_df = fx_model.domestic_ir_model.discount_path(times, x_dom)
        df_t = dom_df[:, -1]
    else:
        sim_res = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        fx_paths = sim_res[-1] if isinstance(sim_res, tuple) else sim_res
        s_t = fx_paths[:, -1]
        if hasattr(fx_model, "domestic_discount_factor"):
            df_val = float(fx_model.domestic_discount_factor(maturity_yrs))
            df_t = np.full(n_paths, df_val, dtype=np.float64)
        else:
            df_t = np.ones(n_paths, dtype=np.float64)

    if is_call:
        exercised = s_t > strike
    else:
        exercised = s_t < strike
    exercised_arr = np.asarray(exercised, dtype=np.float64)

    if is_cash:
        payoff = notional * cash_amount * exercised_arr * df_t
    else:
        payoff = notional * s_t * exercised_arr * df_t

    price = float(np.mean(payoff))
    std_error = float(np.std(payoff) / np.sqrt(n_paths))

    try:
        ana_res = benchmark_price_digital_option(
            model=fx_model,
            strike=strike,
            maturity_yrs=maturity_yrs,
            notional=notional,
            option_type="call" if is_call else "put",
            payoff_type=payoff_type,
            cash_amount=cash_amount,
        )
        ana_price: float | None = ana_res["price"]
    except (TypeError, NotImplementedError):
        ana_price = None

    res_dict: dict[str, float | np.ndarray] = {
        "price": price,
        "std_error": std_error,
        "fx_terminal": s_t,
    }
    if ana_price is not None:
        res_dict["analytical_benchmark_price"] = ana_price

    return PricingResult(res_dict)


def _resolve_payoff_type(payoff_type: str) -> bool:
    """Resolve a binary ``payoff_type`` string to its cash flag.

    Returns:
        True for "cash" cash-or-nothing, False for "asset" asset-or-nothing.
    """
    if isinstance(payoff_type, str):
        resolved = payoff_type.strip().lower()
        if resolved not in ("cash", "asset"):
            msg = (
                f"payoff_type must be 'cash' or 'asset', "
                f"got {payoff_type!r}"
            )
            raise ValueError(msg)
        return resolved == "cash"
    msg = f"payoff_type must be a str, got {type(payoff_type).__name__}"
    raise TypeError(msg)


def _resolve_option_type(option_type: OptionType | str) -> bool:
    """Resolve an :class:`OptionType` member or string to a call flag."""
    if isinstance(option_type, str):
        try:
            resolved = OptionType(option_type.strip().lower())
        except ValueError:
            msg = (
                f"option_type must be OptionType.CALL, OptionType.PUT, "
                f"'call', or 'put', got {option_type!r}"
            )
            raise ValueError(msg) from None
    elif isinstance(option_type, OptionType):
        resolved = option_type
    else:
        msg = (
            f"option_type must be an OptionType or str, "
            f"got {type(option_type).__name__}"
        )
        raise TypeError(msg)
    return resolved is OptionType.CALL


# ---------------------------------------------------------------------------
# Inflation Pricing Engine
# ---------------------------------------------------------------------------


def benchmark_price_zero_coupon_inflation_swap(
    model: InflationModel,
    strike_rate_ann: float,
    maturity_yrs: float,
    notional: float = 1.0,
    is_payer: bool = True,
) -> PricingResult:
    """Analytical benchmark pricing for a Zero-Coupon Inflation Swap (ZCIS).

    Args:
        model: An instantiated :class:`~xvasim.models.base.InflationModel`.
        strike_rate_ann: Annualised fixed swap rate :math:`K` (e.g. 0.025 for 2.5%).
        maturity_yrs: Swap maturity in years.
        notional: Trade notional amount.
        is_payer: If True, pays fixed and receives inflation; if False, receives fixed.

    Returns:
        :class:`PricingResult` with ``"price"``, ``"fair_swap_rate"``,
        ``"forward_cpi"``.
    """
    if not isinstance(model, InflationModel):
        msg = f"model must be an InflationModel, got {type(model).__name__}"
        raise TypeError(msg)

    fair_swap_rate = model.zero_coupon_inflation_swap_rate(maturity_yrs)
    forward_cpi_val = model.forward_cpi(maturity_yrs)
    k_comp = (1.0 + strike_rate_ann) ** maturity_yrs - 1.0

    if hasattr(model, "interpolate_nominal_df"):
        p_nom = float(model.interpolate_nominal_df(maturity_yrs))
    elif hasattr(model, "nominal_ir_model"):
        p_nom = float(model.nominal_ir_model.interpolate_discount_factor(maturity_yrs))
    else:
        p_nom = 1.0

    fwd_float_comp = (forward_cpi_val / model.base_cpi) - 1.0
    unit_net = (fwd_float_comp - k_comp) if is_payer else (k_comp - fwd_float_comp)
    price = notional * p_nom * unit_net
    return PricingResult(
        price=float(price),
        fair_swap_rate=fair_swap_rate,
        forward_cpi=forward_cpi_val,
    )


def _b_function_kernel(kappa_ann: float, start_yrs: float, horizon_yrs: float) -> float:
    r"""B-kernel :math:`B(u,T) = (1 - e^{-\kappa (T - u)}) / \kappa`.

    Returns the remaining basis-point sensitivity of a horizon-:math:`T` claim to
    the short-rate state observed at time :math:`u`.

    Args:
        kappa_ann: Mean-reversion speed (annualised).
        start_yrs: Observation time :math:`u` in years.
        horizon_yrs: Claim horizon :math:`T` in years.

    Returns:
        The B-kernel value (years).
    """
    tau = max(horizon_yrs - start_yrs, 0.0)
    if abs(kappa_ann) < 1e-10:
        return tau
    return (1.0 - np.exp(-kappa_ann * tau)) / kappa_ann


def _ir_b_kernel_profile(
    ir_model: InterestRateModel,
) -> tuple[float, typing.Callable[[float], float]]:
    """Extract the Gaussian ``(kappa, sigma(t))`` volatility profile of an IR model.

    Args:
        ir_model: An instantaneous short-rate model.

    Returns:
        A tuple ``(kappa_ann, sigma_fn)`` where ``sigma_fn(t)`` returns the
        annualised short-rate volatility at time ``t``.

    Raises:
        ValueError: If the model does not expose a Gaussian B-kernel structure.
    """
    if isinstance(ir_model, LGMModel):
        return ir_model.kappa_ann, ir_model.sigma_at
    if isinstance(ir_model, HullWhite1FModel):
        return ir_model.a_ann, lambda t: ir_model.sigma_ann
    msg = (
        "Year-on-year convexity adjustment requires Hull-White or LGM real-rate "
        f"drivers, got {type(ir_model).__name__}"
    )
    raise ValueError(msg)


def _integrated_real_rate_variance(
    ir_model: InterestRateModel,
    start_yrs: float,
    end_yrs: float,
    horizon_yrs: float,
) -> float:
    r"""Integrated real short-rate variance over ``[start_yrs, end_yrs]``.

    Computes :math:`\int_s^t \sigma_r(u)^2 B_r(u,T)^2 du`.

    Args:
        ir_model: The real interest rate model.
        start_yrs: Lower integration bound in years.
        end_yrs: Upper integration bound in years.
        horizon_yrs: B-kernel horizon :math:`T` in years.

    Returns:
        The integrated variance (decimal squared years).
    """
    if end_yrs <= start_yrs:
        return 0.0
    kappa_ann, sigma_fn = _ir_b_kernel_profile(ir_model)
    n_steps = 100
    grid = np.linspace(start_yrs, end_yrs, n_steps + 1)
    dt_int = (end_yrs - start_yrs) / n_steps
    total = 0.0
    for index in range(n_steps):
        t_mid = 0.5 * (grid[index] + grid[index + 1])
        b_val = _b_function_kernel(kappa_ann, t_mid, horizon_yrs)
        sig_val = sigma_fn(t_mid)
        total += sig_val * sig_val * b_val * b_val * dt_int
    return float(total)


def _integrated_real_cpi_covariance(
    model: JarrowYildirimModel,
    start_yrs: float,
    end_yrs: float,
    horizon_yrs: float,
) -> float:
    r"""Integrated real-rate / CPI covariance over ``[start_yrs, end_yrs]``.

    Computes :math:`\sigma_I \rho_{rI} \int_s^t \sigma_r(u) B_r(u,T) du`.

    Args:
        model: A :class:`JarrowYildirimModel`.
        start_yrs: Lower integration bound in years.
        end_yrs: Upper integration bound in years.
        horizon_yrs: B-kernel horizon :math:`T` in years.

    Returns:
        The integrated covariance (decimal squared years).
    """
    if end_yrs <= start_yrs:
        return 0.0
    kappa_ann, sigma_fn = _ir_b_kernel_profile(model.real_ir_model)
    rho_r_i = float(model.correlation_matrix[1, 2])
    vol_cpi = model.cpi_vol_ann
    n_steps = 100
    grid = np.linspace(start_yrs, end_yrs, n_steps + 1)
    dt_int = (end_yrs - start_yrs) / n_steps
    total = 0.0
    for index in range(n_steps):
        t_mid = 0.5 * (grid[index] + grid[index + 1])
        b_val = _b_function_kernel(kappa_ann, t_mid, horizon_yrs)
        total += vol_cpi * sigma_fn(t_mid) * rho_r_i * b_val * dt_int
    return float(total)


def benchmark_price_year_on_year_inflation_swap(
    model: InflationModel,
    fixed_rate_ann: float,
    payment_times_yrs: np.ndarray | list[float],
    notional: float = 1.0,
    is_payer: bool = True,
) -> PricingResult:
    """Analytical benchmark pricing for a Year-on-Year (YoY) Inflation Swap.

    For each period :math:`[t_{i-1}, t_i]` the discounted period payoff is computed
    in closed form from the expectation of the CPI return under the :math:`t_i`
    forward measure:

    .. math::
        \\mathbb{E}^{\\mathbb{Q}^{t_i}}\\left[\\frac{I(t_i)}{I(t_{i-1})}\\right]

    - :class:`BlackInflationModel`: the forward CPI curve is drift-less under the
      forward measure, so the expected return equals :math:`F(0,t_i)/F(0,t_{i-1})`
      exactly (no convexity adjustment).
    - :class:`JarrowYildirimModel`: a convexity adjustment is applied using the
      real-rate variance profile
      :math:`\\exp(-\\tfrac{1}{2}\\Lambda_r(t_i) + \\tfrac{1}{2}\\Lambda_r(t_{i-1})
      + \\tfrac{1}{2} V_r^{cond}(t_{i-1}, t_i)
      - \\sigma_I \\sigma_r \\rho_{rI} \\int_{t_{i-1}}^{t_i} B_r(u, t_i) du )`
      with :math:`\\Lambda_r(T) = \\int_0^T \\sigma_r(u)^2 B_r(u, T)^2 du` and
      :math:`V_r^{cond}(s, t) = \\int_s^t \\sigma_r(u)^2 B_r(u, t)^2 du`.

    The period PV equals :math:`P_n(0,t_i)\\,(R_i - 1) - K (t_i - t_{i-1}) P_n(0,t_i)`
    per unit notional, signed by ``is_payer``.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InflationModel`.
        fixed_rate_ann: Annualised fixed swap coupon rate (e.g. 0.025 for 2.5%).
        payment_times_yrs: Tenors / payment times in years.
        notional: Trade notional amount.
        is_payer: If True, pays fixed and receives inflation; if False, receives fixed.

    Returns:
        :class:`PricingResult` with ``"price"``, ``"fair_swap_rate"``, and
        ``"period_cash_flows"``.
    """
    if not isinstance(model, InflationModel):
        msg = f"model must be an InflationModel, got {type(model).__name__}"
        raise TypeError(msg)

    pay_times = np.sort(np.asarray(payment_times_yrs, dtype=np.float64))
    if len(pay_times) == 0:
        return PricingResult(price=0.0, fair_swap_rate=0.0, period_cash_flows=[])

    has_nominal_df = hasattr(model, "interpolate_nominal_df")
    nominal_ir = getattr(model, "nominal_ir_model", None)

    period_cash_flows: list[float] = []
    float_pvs: list[float] = []
    discount_weights: list[float] = []

    prev_t = 0.0
    for curr_t_val in pay_times:
        curr_t = float(curr_t_val)
        d_period = curr_t - prev_t
        fwd_start = model.forward_cpi(prev_t)
        fwd_end = model.forward_cpi(curr_t)
        naive_return = fwd_end / max(fwd_start, 1e-18)

        if isinstance(model, JarrowYildirimModel):
            lam_end = _integrated_real_rate_variance(
                model.real_ir_model, 0.0, curr_t, curr_t
            )
            lam_start = _integrated_real_rate_variance(
                model.real_ir_model, 0.0, prev_t, prev_t
            )
            var_cond = _integrated_real_rate_variance(
                model.real_ir_model, prev_t, curr_t, curr_t
            )
            cov_r_i = _integrated_real_cpi_covariance(
                model, prev_t, curr_t, curr_t
            )
            adjustment = np.exp(
                -0.5 * lam_end + 0.5 * lam_start + 0.5 * var_cond - cov_r_i
            )
            adjusted_return = naive_return * float(adjustment)
        else:
            adjusted_return = naive_return

        if has_nominal_df:
            black_model = typing.cast(BlackInflationModel, model)
            p_nom = float(black_model.interpolate_nominal_df(curr_t))
        elif nominal_ir is not None:
            p_nom = float(nominal_ir.interpolate_discount_factor(curr_t))
        else:
            p_nom = 1.0

        float_pv = p_nom * (adjusted_return - 1.0)
        fixed_pv = fixed_rate_ann * d_period * p_nom
        net_pv = (float_pv - fixed_pv) if is_payer else (fixed_pv - float_pv)

        period_cash_flows.append(notional * float(net_pv))
        float_pvs.append(float(float_pv))
        discount_weights.append(d_period * p_nom)

        prev_t = curr_t

    price = float(np.sum(period_cash_flows))
    sum_float = float(np.sum(float_pvs))
    sum_weights = float(np.sum(discount_weights))
    fair_swap_rate = sum_float / max(sum_weights, 1e-18)

    return PricingResult(
        price=price,
        fair_swap_rate=fair_swap_rate,
        period_cash_flows=period_cash_flows,
    )


def price_zero_coupon_inflation_swap(
    model: InflationModel,
    strike_rate_ann: float,
    maturity_yrs: float,
    notional: float = 1.0,
    is_payer: bool = True,
    n_paths: int | None = 10_000,
    n_steps: int = 50,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    """Price a Zero-Coupon Inflation Swap (ZCIS) via Monte Carlo simulation.

    In a zero-coupon inflation swap with maturity :math:`T`:
    - Inflation leg pays :math:`N \\times \\left(\\frac{I(T)}{I(0)} - 1\\right)`.
    - Fixed leg pays :math:`N \\times \\left((1 + K)^T - 1\\right)`.
    - Payer swap pays fixed rate :math:`K` and receives floating inflation.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InflationModel`.
        strike_rate_ann: Annualised fixed swap rate :math:`K` (e.g. 0.025 for 2.5%).
        maturity_yrs: Swap maturity in years.
        notional: Trade notional amount.
        is_payer: If True, pays fixed and receives inflation; if False, receives fixed.
        n_paths: Number of Monte Carlo paths (default: 10,000). If None, computes
            analytical closed form benchmark.
        n_steps: Number of simulation steps (if Monte Carlo).
        seed: Optional random seed.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` with ``price``, ``fair_swap_rate``, ``forward_cpi``,
        ``analytical_benchmark_price``, and optionally ``std_error`` (for Monte Carlo).
    """
    if not isinstance(model, InflationModel):
        msg = f"model must be an InflationModel, got {type(model).__name__}"
        raise TypeError(msg)

    ana_res = benchmark_price_zero_coupon_inflation_swap(
        model=model,
        strike_rate_ann=strike_rate_ann,
        maturity_yrs=maturity_yrs,
        notional=notional,
        is_payer=is_payer,
    )

    if n_paths is None:
        return ana_res

    # Monte Carlo pricing
    sim_res = model.simulate_paths(
        maturity_yrs=maturity_yrs,
        n_paths=n_paths,
        n_steps=n_steps,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )

    cpi_t = sim_res.cpi_index[:, -1]
    df_t = sim_res.nominal_discount_factors[:, -1]

    k_comp = (1.0 + strike_rate_ann) ** maturity_yrs - 1.0
    float_payoff = (cpi_t / model.base_cpi) - 1.0
    net_payoff = (float_payoff - k_comp) if is_payer else (k_comp - float_payoff)
    pv_paths = notional * net_payoff * df_t

    price = float(np.mean(pv_paths))
    std_error = float(np.std(pv_paths) / np.sqrt(n_paths))

    return PricingResult(
        price=price,
        std_error=std_error,
        analytical_benchmark_price=ana_res["price"],
        fair_swap_rate=ana_res["fair_swap_rate"],
        forward_cpi=ana_res["forward_cpi"],
    )


def price_year_on_year_inflation_swap(
    model: InflationModel,
    fixed_rate_ann: float,
    payment_times_yrs: np.ndarray | list[float],
    notional: float = 1.0,
    is_payer: bool = True,
    n_paths: int = 10_000,
    n_steps_per_year: int = 12,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    """Price a Year-on-Year (YoY) Inflation Swap via Monte Carlo simulation.

    For each period :math:`[t_{i-1}, t_i]`:
    - Floating rate: :math:`\\frac{I(t_i) - I(t_{i-1})}{I(t_{i-1})}`.
    - Fixed rate: :math:`K \\times (t_i - t_{i-1})`.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InflationModel`.
        fixed_rate_ann: Annualised fixed swap coupon rate (e.g. 0.025 for 2.5%).
        payment_times_yrs: Tenors / payment times in years.
        notional: Trade notional amount.
        is_payer: If True, pays fixed and receives inflation; if False, receives fixed.
        n_paths: Number of Monte Carlo paths.
        n_steps_per_year: Number of simulation steps per year.
        seed: Optional random seed.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` with ``price``, ``std_error``, and ``period_cash_flows``.
    """
    if not isinstance(model, InflationModel):
        msg = f"model must be an InflationModel, got {type(model).__name__}"
        raise TypeError(msg)

    pay_times = np.sort(np.asarray(payment_times_yrs, dtype=np.float64))
    if len(pay_times) == 0:
        return PricingResult(price=0.0, std_error=0.0, period_cash_flows=[])

    ana_res = benchmark_price_year_on_year_inflation_swap(
        model=model,
        fixed_rate_ann=fixed_rate_ann,
        payment_times_yrs=pay_times,
        notional=notional,
        is_payer=is_payer,
    )

    maturity_yrs = float(pay_times[-1])
    n_steps = max(int(np.ceil(maturity_yrs * n_steps_per_year)), len(pay_times))

    sim_res = model.simulate_paths(
        maturity_yrs=maturity_yrs,
        n_paths=n_paths,
        n_steps=n_steps,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )

    times = sim_res.times
    cpi_paths = sim_res.cpi_index
    df_paths = sim_res.nominal_discount_factors

    # Map payment times to nearest simulation grid index
    time_indices = [int(np.argmin(np.abs(times - t_val))) for t_val in pay_times]

    total_pv_paths = np.zeros(n_paths, dtype=np.float64)
    period_pvs: list[float] = []

    prev_idx = 0
    prev_t = 0.0
    for curr_idx, curr_t in zip(time_indices, pay_times, strict=True):
        dt_period = curr_t - prev_t
        cpi_prev = cpi_paths[:, prev_idx]
        cpi_curr = cpi_paths[:, curr_idx]
        df_curr = df_paths[:, curr_idx]

        float_return = (cpi_curr - cpi_prev) / np.maximum(cpi_prev, 1e-18)
        fixed_return = fixed_rate_ann * dt_period

        net_return = (
            (float_return - fixed_return) if is_payer else (fixed_return - float_return)
        )
        period_pv = notional * net_return * df_curr
        total_pv_paths += period_pv
        period_pvs.append(float(np.mean(period_pv)))

        prev_idx = curr_idx
        prev_t = curr_t

    price = float(np.mean(total_pv_paths))
    std_error = float(np.std(total_pv_paths) / np.sqrt(n_paths))

    return PricingResult(
        price=price,
        std_error=std_error,
        period_cash_flows=period_pvs,
        analytical_benchmark_price=float(ana_res["price"]),
        fair_swap_rate=float(ana_res["fair_swap_rate"]),
    )

def benchmark_price_consumer_price_index_option(
    model: InflationModel,
    strike_rate_ann: float,
    maturity_yrs: float,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
) -> PricingResult:
    """Analytical benchmark pricing for a European Zero-Coupon CPI Option.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InflationModel`.
        strike_rate_ann: Annualised strike inflation rate :math:`K`.
        maturity_yrs: Option expiry in years.
        notional: Trade notional amount.
        option_type: :class:`OptionType` or string (``'call'`` / ``'put'``).

    Returns:
        :class:`PricingResult` with ``"price"`` and ``"forward_cpi"``.
    """
    if not isinstance(model, InflationModel):
        msg = f"model must be an InflationModel, got {type(model).__name__}"
        raise TypeError(msg)

    if isinstance(option_type, str):
        try:
            resolved = OptionType(option_type.strip().lower())
        except ValueError:
            msg = (
                f"option_type must be OptionType.CALL, OptionType.PUT, "
                f"'call', or 'put', got {option_type!r}"
            )
            raise ValueError(msg) from None
    elif isinstance(option_type, OptionType):
        resolved = option_type
    else:
        msg = (
            f"option_type must be an OptionType or str, "
            f"got {type(option_type).__name__}"
        )
        raise TypeError(msg)

    is_call = resolved is OptionType.CALL
    k_comp = (1.0 + strike_rate_ann) ** maturity_yrs
    forward_cpi_val = model.forward_cpi(maturity_yrs)
    fwd_ratio = forward_cpi_val / model.base_cpi

    if isinstance(model, BlackInflationModel):
        price_val = model.price_consumer_price_index_option_analytical(
            strike_rate_ann=strike_rate_ann,
            maturity_yrs=maturity_yrs,
            notional=notional,
            is_call=is_call,
        )
        return PricingResult(price=price_val, forward_cpi=forward_cpi_val)

    if isinstance(model, JarrowYildirimModel):
        p_nom = float(model.nominal_ir_model.interpolate_discount_factor(maturity_yrs))
        tot_var = model.total_variance_at(maturity_yrs)
        total_std = np.sqrt(max(tot_var, 1e-16))

        if total_std < 1e-12:
            intrinsic = (
                max(fwd_ratio - k_comp, 0.0)
                if is_call
                else max(k_comp - fwd_ratio, 0.0)
            )
            return PricingResult(
                price=notional * p_nom * intrinsic,
                forward_cpi=forward_cpi_val,
            )

        d1 = (np.log(fwd_ratio / k_comp) + 0.5 * tot_var) / total_std
        d2 = d1 - total_std

        if is_call:
            pv = p_nom * (
                fwd_ratio * float(norm.cdf(d1)) - k_comp * float(norm.cdf(d2))
            )
        else:
            pv = p_nom * (
                k_comp * float(norm.cdf(-d2)) - fwd_ratio * float(norm.cdf(-d1))
            )
        return PricingResult(
            price=float(notional * pv),
            forward_cpi=forward_cpi_val,
        )

    p_nom = (
        float(model.interpolate_nominal_df(maturity_yrs))
        if hasattr(model, "interpolate_nominal_df")
        else 1.0
    )
    intrinsic = (
        max(fwd_ratio - k_comp, 0.0) if is_call else max(k_comp - fwd_ratio, 0.0)
    )
    return PricingResult(
        price=notional * p_nom * intrinsic,
        forward_cpi=forward_cpi_val,
    )

def price_consumer_price_index_option(
    model: InflationModel,
    strike_rate_ann: float,
    maturity_yrs: float,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    n_paths: int | None = 10_000,
    n_steps: int = 50,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    """Price a European Zero-Coupon CPI option via Monte Carlo.

    Payoff at maturity :math:`T`:
    - Call (Caplet): :math:`N \\times \\max(I(T)/I(0) - (1+K)^T, 0)`
    - Put (Floorlet): :math:`N \\times \\max((1+K)^T - I(T)/I(0), 0)`

    Args:
        model: An instantiated :class:`~xvasim.models.base.InflationModel`.
        strike_rate_ann: Annualised strike inflation rate :math:`K`.
        maturity_yrs: Option expiry in years.
        notional: Trade notional amount.
        option_type: :class:`OptionType` or string (``'call'`` / ``'put'``).
        n_paths: Number of Monte Carlo paths (default: 10,000). If None, computes
            analytical closed-form benchmark.
        n_steps: Number of simulation steps (for Monte Carlo).
        seed: Optional random seed.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error`` (for MC),
        ``analytical_benchmark_price``, and ``forward_cpi``.
    """
    if not isinstance(model, InflationModel):
        msg = f"model must be an InflationModel, got {type(model).__name__}"
        raise TypeError(msg)

    ana_res = benchmark_price_consumer_price_index_option(
        model=model,
        strike_rate_ann=strike_rate_ann,
        maturity_yrs=maturity_yrs,
        notional=notional,
        option_type=option_type,
    )

    if n_paths is None:
        return ana_res

    if isinstance(option_type, str):
        resolved = OptionType(option_type.strip().lower())
    else:
        resolved = option_type

    is_call = resolved is OptionType.CALL
    k_comp = (1.0 + strike_rate_ann) ** maturity_yrs

    sim_res = model.simulate_paths(
        maturity_yrs=maturity_yrs,
        n_paths=n_paths,
        n_steps=n_steps,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )

    cpi_t = sim_res.cpi_index[:, -1]
    df_t = sim_res.nominal_discount_factors[:, -1]
    ratio_t = cpi_t / model.base_cpi

    if is_call:
        intrinsic_paths = np.maximum(ratio_t - k_comp, 0.0)
    else:
        intrinsic_paths = np.maximum(k_comp - ratio_t, 0.0)

    payoff = notional * intrinsic_paths * df_t
    price_mc = float(np.mean(payoff))
    std_err = float(np.std(payoff) / np.sqrt(n_paths))

    return PricingResult(
        price=price_mc,
        std_error=std_err,
        analytical_benchmark_price=ana_res["price"],
        forward_cpi=ana_res["forward_cpi"],
    )

# ---------------------------------------------------------------------------
# Interest Rate Swap & Cross-Currency Swap Pricing
# ---------------------------------------------------------------------------


def _parse_swap_leg_type(
    leg_type: SwapLegType | str, name: str = "leg_type"
) -> SwapLegType:
    """Parse and validate a SwapLegType enum or string representation."""
    if isinstance(leg_type, str):
        try:
            return SwapLegType(leg_type.strip().lower())
        except ValueError:
            msg = (
                f"{name} must be SwapLegType.FIXED, SwapLegType.FLOATING, "
                f"'fixed', or 'floating', got {leg_type!r}"
            )
            raise ValueError(msg) from None
    elif isinstance(leg_type, SwapLegType):
        return leg_type
    else:
        msg = f"{name} must be a SwapLegType or str, got {type(leg_type).__name__}"
        raise TypeError(msg)


def _generate_swap_schedule(
    tenor_yrs: float | None,
    payment_times_yrs: np.ndarray | list[float] | None,
    pay_freq_yrs: float,
) -> np.ndarray:
    """Generate or validate sorted payment times in years."""
    if payment_times_yrs is not None:
        pay_times = np.sort(np.asarray(payment_times_yrs, dtype=np.float64))
        if len(pay_times) == 0:
            raise ValueError("payment_times_yrs must not be empty.")
        if float(pay_times[0]) <= 0.0:
            raise ValueError("Payment times must be strictly positive.")
        return pay_times
    elif tenor_yrs is not None:
        if tenor_yrs <= 0.0:
            raise ValueError("tenor_yrs must be strictly positive.")
        if pay_freq_yrs <= 0.0:
            raise ValueError("pay_freq_yrs must be strictly positive.")
        n_periods = max(1, int(np.round(tenor_yrs / pay_freq_yrs)))
        dt = tenor_yrs / n_periods
        return np.array([(k + 1) * dt for k in range(n_periods)], dtype=np.float64)
    else:
        raise ValueError("Must provide either tenor_yrs or payment_times_yrs.")


def benchmark_price_interest_rate_swap(
    model: InterestRateModel | LGMParams,
    fixed_rate_ann: float,
    tenor_yrs: float | None = None,
    payment_times_yrs: np.ndarray | list[float] | None = None,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    spread_ann: float = 0.0,
    is_payer: bool = True,
) -> PricingResult:
    r"""Analytical closed-form benchmark pricing for a single-currency IRS.

    Evaluates the exact present value from the model's initial discount curve.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        fixed_rate_ann: Annualised fixed coupon rate :math:`K` (e.g. 0.03 for 3%).
        tenor_yrs: Total swap tenor in years (used if *payment_times_yrs* is None).
        payment_times_yrs: Custom array or list of payment dates in years.
        pay_freq_yrs: Coupon payment frequency in years (default: 0.5 = semi-annual).
        notional: Swap notional amount (default: 1.0).
        spread_ann: Annualised spread added to the floating rate (default: 0.0).
        is_payer: True for Payer IRS, False for Receiver IRS.

    Returns:
        :class:`PricingResult` containing analytical ``price``, ``fixed_leg_pv``,
        ``floating_leg_pv``, ``fair_swap_rate``, ``annuity``, and ``period_cash_flows``.
    """
    return price_interest_rate_swap(
        model=model,
        fixed_rate_ann=fixed_rate_ann,
        tenor_yrs=tenor_yrs,
        payment_times_yrs=payment_times_yrs,
        pay_freq_yrs=pay_freq_yrs,
        notional=notional,
        spread_ann=spread_ann,
        is_payer=is_payer,
        n_paths=None,
    )

def price_interest_rate_swap(
    model: InterestRateModel | LGMParams,
    fixed_rate_ann: float,
    tenor_yrs: float | None = None,
    payment_times_yrs: np.ndarray | list[float] | None = None,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    spread_ann: float = 0.0,
    is_payer: bool = True,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price a single-currency vanilla Interest Rate Swap (IRS) under any IR model.

    A vanilla IRS exchanges fixed-rate coupon payments for floating-rate
    coupon payments (e.g. forward Ibor / Libor / SOFR) on a series of
    payment dates :math:`T_1, T_2, \dots, T_n`.

    - **Payer Swap** (``is_payer=True``): Pays fixed rate :math:`K`, receives
      floating rate :math:`L(T_{i-1}, T_i) + s`.
    - **Receiver Swap** (``is_payer=False``): Receives fixed rate :math:`K`,
      pays floating rate :math:`L(T_{i-1}, T_i) + s`.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            (such as :class:`~xvasim.models.ir.LGMModel`,
            :class:`~xvasim.models.ir.HullWhite1FModel`,
            :class:`~xvasim.models.ir.VasicekModel`,
            :class:`~xvasim.models.ir.CIRInterestRateModel`)
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        fixed_rate_ann: Annualised fixed coupon rate :math:`K` (e.g. 0.03 for 3%).
        tenor_yrs: Total swap tenor in years (used if *payment_times_yrs* is None).
        payment_times_yrs: Custom array or list of payment dates in years.
        pay_freq_yrs: Coupon payment frequency in years (default: 0.5 = semi-annual).
        notional: Swap notional amount (default: 1.0).
        spread_ann: Annualised spread added to the floating rate (default: 0.0).
        is_payer: True for Payer IRS, False for Receiver IRS.
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, computes the exact analytical closed-form price from
            the discount curve.
        n_steps_per_year: Number of simulation steps per year (for Monte Carlo).
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing:

        - ``"price"`` — Net present value (PV) of the swap.
        - ``"fixed_leg_pv"`` — Present value of the fixed leg.
        - ``"floating_leg_pv"`` — Present value of the floating leg.
        - ``"fair_swap_rate"`` — Par/fair annualised swap rate :math:`S_0`.
        - ``"annuity"`` — Forward annuity / PV01 :math:`A_0 = \sum_i \tau_i P(0, T_i)`.
        - ``"std_error"`` — Monte Carlo standard error (if ``n_paths`` is provided).
        - ``"analytical_benchmark_price"`` — Exact analytical benchmark price.
        - ``"period_cash_flows"`` — List of detailed period cash flow dictionaries.
    """
    ir_model = _get_ir_model(model)
    pay_times = _generate_swap_schedule(tenor_yrs, payment_times_yrs, pay_freq_yrs)
    n_periods = len(pay_times)

    # Period boundaries: T_0 = 0.0, T_1, ..., T_n
    t_starts = np.insert(pay_times[:-1], 0, 0.0)
    t_ends = pay_times
    tau_vec = t_ends - t_starts

    # Initial curve discount factors
    p_ends = np.array(
        [float(ir_model.interpolate_discount_factor(t)) for t in t_ends],
        dtype=np.float64,
    )
    p_starts = np.array(
        [float(ir_model.interpolate_discount_factor(t)) for t in t_starts],
        dtype=np.float64,
    )

    # Annuity A_0 = sum tau_i * P(0, T_i)
    annuity = float(np.sum(tau_vec * p_ends))

    # Analytical pricing:
    # Floating leg PV (without spread) = P(0, T_0) - P(0, T_n) = 1.0 - P(0, T_n)
    float_leg_pv_clean = float(p_starts[0] - p_ends[-1])
    float_leg_pv_analytical = notional * (float_leg_pv_clean + spread_ann * annuity)
    fixed_leg_pv_analytical = notional * fixed_rate_ann * annuity

    if is_payer:
        price_analytical = float_leg_pv_analytical - fixed_leg_pv_analytical
    else:
        price_analytical = fixed_leg_pv_analytical - float_leg_pv_analytical

    fair_swap_rate = float_leg_pv_clean / max(annuity, 1e-18)

    period_cfs: list[dict[str, typing.Any]] = []
    for i in range(n_periods):
        fwd_rate = float((p_starts[i] / max(p_ends[i], 1e-18) - 1.0) / tau_vec[i])
        period_cfs.append(
            {
                "period": i + 1,
                "start_time_yrs": float(t_starts[i]),
                "end_time_yrs": float(t_ends[i]),
                "tau_yrs": float(tau_vec[i]),
                "discount_factor": float(p_ends[i]),
                "forward_rate": fwd_rate,
                "fixed_cash_flow": float(notional * fixed_rate_ann * tau_vec[i]),
                "expected_floating_cash_flow": float(
                    notional * (fwd_rate + spread_ann) * tau_vec[i]
                ),
            }
        )

    # Return pure analytical results if n_paths is None
    if n_paths is None:
        return PricingResult(
            price=price_analytical,
            fixed_leg_pv=fixed_leg_pv_analytical,
            floating_leg_pv=float_leg_pv_analytical,
            analytical_benchmark_price=price_analytical,
            fair_swap_rate=fair_swap_rate,
            annuity=annuity,
            period_cash_flows=period_cfs,
        )

    # Monte Carlo pricing
    maturity_yrs = float(t_ends[-1])
    n_steps = max(int(np.ceil(maturity_yrs * n_steps_per_year)), len(pay_times) * 2)
    sim_times = np.linspace(0.0, maturity_yrs, n_steps + 1)

    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )

    # Path-wise discount factors D(0, t_k)
    df_paths = ir_model.discount_path(sim_times, x_paths)

    time_indices_start = [
        int(np.argmin(np.abs(sim_times - t))) for t in t_starts
    ]
    time_indices_end = [int(np.argmin(np.abs(sim_times - t))) for t in t_ends]

    pv_fixed_paths = np.zeros(n_paths, dtype=np.float64)
    pv_floating_paths = np.zeros(n_paths, dtype=np.float64)

    for i in range(n_periods):
        tau = float(tau_vec[i])
        idx_start = time_indices_start[i]
        idx_end = time_indices_end[i]
        t_start = float(t_starts[i])
        t_end = float(t_ends[i])

        if t_start == 0.0:
            df_0_tend = float(ir_model.interpolate_discount_factor(t_end))
            l_paths = np.full(n_paths, (1.0 / df_0_tend - 1.0) / tau, dtype=np.float64)
        else:
            p_mat = ir_model.zero_coupon_bond(t_start, t_end, x_paths[:, idx_start])
            l_paths = (1.0 / np.maximum(p_mat, 1e-18) - 1.0) / tau

        cf_fixed = notional * fixed_rate_ann * tau
        cf_float = notional * (l_paths + spread_ann) * tau

        df_pay = df_paths[:, idx_end]
        pv_fixed_paths += cf_fixed * df_pay
        pv_floating_paths += cf_float * df_pay

    if is_payer:
        pv_net_paths = pv_floating_paths - pv_fixed_paths
    else:
        pv_net_paths = pv_fixed_paths - pv_floating_paths

    price_mc = float(np.mean(pv_net_paths))
    std_error = float(np.std(pv_net_paths) / np.sqrt(n_paths))
    fixed_leg_pv_mc = float(np.mean(pv_fixed_paths))
    float_leg_pv_mc = float(np.mean(pv_floating_paths))

    return PricingResult(
        price=price_mc,
        std_error=std_error,
        fixed_leg_pv=fixed_leg_pv_mc,
        floating_leg_pv=float_leg_pv_mc,
        analytical_benchmark_price=price_analytical,
        fair_swap_rate=fair_swap_rate,
        annuity=annuity,
        period_cash_flows=period_cfs,
    )

# ---------------------------------------------------------------------------
# Public pricing functions: Forward Rate Agreement (FRA)
# ---------------------------------------------------------------------------


def benchmark_price_forward_rate_agreement(
    model: InterestRateModel | LGMParams,
    fixed_rate_ann: float,
    start_yrs: float,
    end_yrs: float,
    notional: float = 1.0,
    is_payer: bool = True,
) -> PricingResult:
    r"""Analytical benchmark pricing for a Forward Rate Agreement (FRA).

    The value today is obtained from the model's initial discount curve via the
    forward rate :math:`F(0;T_1,T_2) = (P(0,T_1)/P(0,T_2)-1)/\tau`:

    .. math::
        V = N\,\tau\,P(0,T_2)\,\bigl(F(0;T_1,T_2) - K\bigr)

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        fixed_rate_ann: Annualised contracted FRA rate :math:`K`.
        start_yrs: Fixing / period start time :math:`T_1` in years.
        end_yrs: Maturity / period end time :math:`T_2` in years.
        notional: FRA notional amount (default: 1.0).
        is_payer: True for paying the fixed rate (receiving floating).

    Returns:
        :class:`PricingResult` containing ``price``, ``forward_rate``,
        ``start_discount_factor``, ``end_discount_factor``, ``fixed_leg_pv``
        and ``floating_leg_pv``.
    """
    return price_forward_rate_agreement(
        model=model,
        fixed_rate_ann=fixed_rate_ann,
        start_yrs=start_yrs,
        end_yrs=end_yrs,
        notional=notional,
        is_payer=is_payer,
        n_paths=None,
    )


def price_forward_rate_agreement(
    model: InterestRateModel | LGMParams,
    fixed_rate_ann: float,
    start_yrs: float,
    end_yrs: float,
    notional: float = 1.0,
    is_payer: bool = True,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price a single-period Forward Rate Agreement (FRA) under any IR model.

    A FRA on the period :math:`[T_1, T_2]` with year fraction
    :math:`\tau = T_2 - T_1` exchanges a fixed rate :math:`K` against the
    floating rate realised at :math:`T_1`,
    :math:`L(T_1;T_1,T_2) = (1/P(T_1,T_2) - 1)/\tau`. The buyer
    (``is_payer=True``) pays fixed and receives floating, the payoff being
    settled at :math:`T_2`.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        fixed_rate_ann: Annualised contracted FRA rate :math:`K` (e.g. 0.03).
        start_yrs: Fixing / period start time :math:`T_1` in years.
        end_yrs: Maturity / period end time :math:`T_2` in years.
        notional: FRA notional amount (default: 1.0).
        is_payer: True for paying the fixed rate, receiving floating.
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, computes the exact analytical price from the discount curve.
        n_steps_per_year: Number of simulation steps per year (for Monte Carlo).
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error``,
        ``analytical_benchmark_price``, ``forward_rate``,
        ``fixed_leg_pv`` and ``floating_leg_pv``.
    """
    ir_model = _get_ir_model(model)
    start = float(start_yrs)
    end = float(end_yrs)
    if start < 0.0:
        raise ValueError("start_yrs must be non-negative.")
    if end <= start:
        raise ValueError("end_yrs must be strictly greater than start_yrs.")

    p_start = float(ir_model.interpolate_discount_factor(start))
    p_end = float(ir_model.interpolate_discount_factor(end))
    tau = end - start
    forward_rate = (p_start / max(p_end, 1e-18) - 1.0) / max(tau, 1e-18)

    floating_leg_pv = notional * forward_rate * tau * p_end
    fixed_leg_pv = notional * fixed_rate_ann * tau * p_end
    if is_payer:
        price_analytical = floating_leg_pv - fixed_leg_pv
    else:
        price_analytical = fixed_leg_pv - floating_leg_pv

    base_result: dict[str, typing.Any] = {
        "forward_rate": float(forward_rate),
        "start_yrs": start,
        "end_yrs": end,
        "tau_yrs": tau,
        "start_discount_factor": float(p_start),
        "end_discount_factor": float(p_end),
        "fixed_leg_pv": float(fixed_leg_pv),
        "floating_leg_pv": float(floating_leg_pv),
        "analytical_benchmark_price": float(price_analytical),
    }

    if n_paths is None:
        return PricingResult(price=float(price_analytical), **base_result)

    maturity = end
    n_steps = max(int(np.ceil(maturity * n_steps_per_year)), 2)
    sim_times = np.linspace(0.0, maturity, n_steps + 1)

    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )
    df_paths = ir_model.discount_path(sim_times, x_paths)

    idx_start = int(np.argmin(np.abs(sim_times - start)))
    idx_end = int(np.argmin(np.abs(sim_times - end)))

    if start == 0.0:
        l_paths = np.full(n_paths, (1.0 / p_end - 1.0) / tau, dtype=np.float64)
    else:
        p_mat = ir_model.zero_coupon_bond(start, end, x_paths[:, idx_start])
        l_paths = (1.0 / np.maximum(p_mat, 1e-18) - 1.0) / tau

    pv_net_paths = notional * tau * (l_paths - fixed_rate_ann) * df_paths[:, idx_end]
    if not is_payer:
        pv_net_paths = -pv_net_paths

    price_mc = float(np.mean(pv_net_paths))
    std_error = float(np.std(pv_net_paths, ddof=1) / np.sqrt(n_paths))

    return PricingResult(price=price_mc, std_error=std_error, **base_result)


def benchmark_price_swaption(
    model: InterestRateModel | LGMParams,
    expiry_yrs: float,
    swap_tenor_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    is_payer: bool = True,
) -> PricingResult:
    r"""Analytical benchmark pricing for a European swaption.

    Currently supports LGM models (or :class:`LGMParams`). The expectation
    of the discounted payoff is evaluated exactly: the closed-form LGM bond
    prices ``P(T_0,T_i)`` give the swap value ``V(T_0)`` as a function of the
    Gaussian state ``x(T_0)``, while the discount factor
    ``D(0,T_0) = P(0,T_0)\exp(-I - \psi_2/2)`` depends on both ``x(T_0)`` and
    the path integral ``I = \int_0^{T_0} e^{-\kappa s}x(s)\,ds``. The pair
    ``(x(T_0), I)`` is bivariate Gaussian, so the price follows from 2D
    Gauss-Hermite quadrature. The option annuity ``A_0 = \sum_i \tau_i
    P(0,T_i)`` and forward swap rate ``S_0 = (P(0,T_0) - P(0,T_n))/A_0``
    are also reported, together with ``normal_vol_ann`` (the annuity-weighted
    *H*-function Bachelier volatility used for LGM swaption calibration).

    Args:
        model: An :class:`~xvasim.models.ir.lgm.LGMModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams`.
        expiry_yrs: Swaption expiry in years.
        swap_tenor_yrs: Underlying swap tenor in years.
        fixed_rate_ann: Annualised fixed rate of the underlying swap.
        pay_freq_yrs: Fixed-leg payment frequency in years (default 0.5).
        notional: Notional amount (default: 1.0).
        is_payer: True for a payer swaption, False for a receiver swaption.

    Returns:
        :class:`PricingResult` containing ``price``, ``forward_swap_rate``,
        ``annuity`` and ``normal_vol_ann``.
    """
    return price_swaption(
        model=model,
        expiry_yrs=expiry_yrs,
        swap_tenor_yrs=swap_tenor_yrs,
        fixed_rate_ann=fixed_rate_ann,
        pay_freq_yrs=pay_freq_yrs,
        notional=notional,
        is_payer=is_payer,
        n_paths=None,
    )


def price_swaption(
    model: InterestRateModel | LGMParams,
    expiry_yrs: float,
    swap_tenor_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    is_payer: bool = True,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price a European (cash-settled) swaption under any IR model.

    The swaption grants the right to enter a :math:`T_0`-into-
    :math:`(T_n - T_0)` payer/pay-fixed or receiver/pay-floating swap. At
    expiry :math:`T_0` the underlying swap value equals
    :math:`V(T_0) = (1 - P(T_0, T_n)) - K\,A(T_0)` for the fixed-pay leg, and
    the option payoff is :math:`\max(\pm V(T_0), 0)`, discounted by the bank
    account.

    For LGM models the result also carries the exact analytical benchmark
    (:func:`benchmark_price_swaption`).

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        expiry_yrs: Swaption expiry in years.
        swap_tenor_yrs: Underlying swap tenor in years.
        fixed_rate_ann: Annualised fixed rate of the underlying swap :math:`K`.
        pay_freq_yrs: Fixed-leg payment frequency in years (default 0.5).
        notional: Notional amount (default: 1.0).
        is_payer: True for a payer swaption, False for a receiver swaption.
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, returns the analytical benchmark (LGM models only).
        n_steps_per_year: Number of simulation steps per year (for Monte Carlo).
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error``,
        ``forward_swap_rate``, ``annuity`` and (for LGM models)
        ``analytical_benchmark_price``.
    """
    ir_model = _get_ir_model(model)
    if expiry_yrs < 0.0:
        raise ValueError("expiry_yrs must be non-negative.")
    if swap_tenor_yrs <= 0.0:
        raise ValueError("swap_tenor_yrs must be strictly positive.")
    if pay_freq_yrs <= 0.0:
        raise ValueError("pay_freq_yrs must be strictly positive.")

    n_periods = max(1, round(swap_tenor_yrs / pay_freq_yrs))
    actual_freq = swap_tenor_yrs / n_periods
    payment_times = np.array(
        [expiry_yrs + actual_freq * (k + 1) for k in range(n_periods)],
        dtype=np.float64,
    )

    dfs0 = np.array(
        [float(ir_model.interpolate_discount_factor(t)) for t in payment_times],
        dtype=np.float64,
    )
    p_0_expiry = float(ir_model.interpolate_discount_factor(expiry_yrs))
    annuity = float(np.sum(actual_freq * dfs0))
    forward_swap_rate = (p_0_expiry - float(dfs0[-1])) / max(annuity, 1e-18)

    is_lgm = isinstance(ir_model, LGMModel)

    if n_paths is None:
        if not is_lgm:
            msg = (
                "benchmark_price_swaption currently supports LGM models (or "
                "LGMParams); pass n_paths to use Monte Carlo pricing instead."
            )
            raise ValueError(msg)
        return _lgm_swaption_benchmark(
            ir_model,
            expiry_yrs,
            swap_tenor_yrs,
            pay_freq_yrs,
            fixed_rate_ann,
            notional,
            is_payer,
        )

    maturity = float(payment_times[-1])
    n_steps = max(int(np.ceil(maturity * n_steps_per_year)), 2)
    sim_times = np.linspace(0.0, maturity, n_steps + 1)

    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )
    df_paths = ir_model.discount_path(sim_times, x_paths)

    idx_expiry = int(np.argmin(np.abs(sim_times - expiry_yrs)))
    x_expiry = x_paths[:, idx_expiry]

    p_at_expiry = np.stack(
        [
            ir_model.zero_coupon_bond(expiry_yrs, float(t), x_expiry)
            for t in payment_times
        ],
        axis=1,
    )
    annuity_paths = p_at_expiry @ (actual_freq * np.ones(n_periods))
    swap_value = (1.0 - p_at_expiry[:, -1]) - fixed_rate_ann * annuity_paths

    if is_payer:
        payoff = np.maximum(swap_value, 0.0)
    else:
        payoff = np.maximum(-swap_value, 0.0)

    pv_paths = notional * payoff * df_paths[:, idx_expiry]
    price_mc = float(np.mean(pv_paths))
    std_error = float(np.std(pv_paths, ddof=1) / np.sqrt(n_paths))

    result = PricingResult(
        price=price_mc,
        std_error=std_error,
        forward_swap_rate=forward_swap_rate,
        annuity=annuity,
        is_payer=is_payer,
        payment_times_yrs=payment_times,
    )
    if is_lgm:
        benchmark = _lgm_swaption_benchmark(
            ir_model,
            expiry_yrs,
            swap_tenor_yrs,
            pay_freq_yrs,
            fixed_rate_ann,
            notional,
            is_payer,
        )
        result["analytical_benchmark_price"] = float(benchmark["price"])
    return result


def _lgm_state_moments(
    ir_model: LGMModel, t: float
) -> tuple[float, float, float, float]:
    """Return ``(var_x, var_i, cov_ix, psi2)`` for the LGM state pair.

    Under the risk-neutral measure the LGM state ``x(t)`` is Gaussian with
    mean zero and variance ``zeta(t)``. The joint law of ``x(t)`` and the
    path integral ``I = int_0^t exp(-kappa*s) x(s) ds`` (which enters the
    discount factor ``D(0,t) = P(0,t) exp(-I - psi2/2)``, where
    ``psi2 = int_0^t exp(-2 kappa s) zeta(s) ds``) is bivariate Gaussian
    with:

    * ``var_x = Var[x(t)]``
    * ``var_i = Var[I]``
    * ``cov_ix = Cov[I, x(t)] = exp(-kappa t) int_0^t zeta(s) ds``
    * ``psi2 = int_0^t exp(-2 kappa s) zeta(s) ds``
    """
    t = float(t)
    if t <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    kappa = ir_model.kappa_ann
    grid = np.linspace(0.0, t, 601)
    zeta_vals = np.asarray([ir_model.zeta(float(s)) for s in grid], dtype=np.float64)

    psi1 = float(np.trapezoid(zeta_vals, grid))
    exp_kt = np.exp(-kappa * grid)
    psi2 = float(np.trapezoid(zeta_vals * exp_kt**2, grid))
    var_x = float(zeta_vals[-1])
    cov_ix = float(np.exp(-kappa * t) * psi1)

    min_vals = np.minimum(grid[:, None], grid[None, :])
    zeta_min = np.interp(min_vals, grid, zeta_vals)
    kernel = np.exp(-2.0 * kappa * np.maximum(grid[:, None], grid[None, :])) * zeta_min
    weights = np.ones_like(grid) * (grid[1] - grid[0])
    weights[0] *= 0.5
    weights[-1] *= 0.5
    var_i = float(np.sum(kernel * np.outer(weights, weights)))

    return (var_x, var_i, cov_ix, psi2)


def _lgm_swaption_benchmark(
    ir_model: LGMModel,
    expiry_yrs: float,
    swap_tenor_yrs: float,
    pay_freq_yrs: float,
    fixed_rate_ann: float,
    notional: float,
    is_payer: bool,
) -> PricingResult:
    r"""Compute the exact swaption benchmark for an LGM model.

    The payoff ``max(+-V(T_0), 0)`` with
    ``V(T_0) = (1 - P(T_0,T_n)) - K A(T_0)`` is discounted under the
    risk-neutral measure using the closed-form LGM bond prices
    ``P(T_0,T_i)(x)`` and the discount factor
    ``D(0,T_0) = P(0,T_0) exp(-I - psi2/2)``. The pair ``(x(T_0), I)`` is
    bivariate Gaussian (see :func:`_lgm_state_moments`), so conditioning on
    ``x = x(T_0)`` gives the exact one-dimensional expectation

    .. math::
        V_0 = N P(0,T_0)\int \varphi(x) \,
        e^{-\text{slope}\,x + \frac12\text{cond} - \frac12\psi^2}
        \,\bigl(\pm V(T_0,x)\bigr)^+ \, dx

    with ``slope = Cov[I,x]/Var[x]`` and
    ``cond = Var[I] - slope^2 Var[x]``. The integrand has a kink at the
    exercise boundary (``V(T_0,x) = 0``), so Gauss-Legendre is applied on
    the two smooth pieces split at that boundary rather than to the whole
    domain (Gauss-Hermite on a kinked payoff converges only algebraically).
    """
    n_periods = max(1, round(swap_tenor_yrs / pay_freq_yrs))
    actual_freq = swap_tenor_yrs / n_periods
    payment_times = np.array(
        [expiry_yrs + actual_freq * (k + 1) for k in range(n_periods)],
        dtype=np.float64,
    )
    dfs = np.array(
        [float(ir_model.interpolate_discount_factor(t)) for t in payment_times],
        dtype=np.float64,
    )
    p_0_expiry = float(ir_model.interpolate_discount_factor(expiry_yrs))
    annuity = float(np.sum(actual_freq * dfs))
    forward_swap_rate = (p_0_expiry - float(dfs[-1])) / max(annuity, 1e-18)

    normal_vol = 0.0
    if expiry_yrs > 0.0:
        zeta = ir_model.zeta(expiry_yrs)
        kappa = ir_model.kappa_ann
        if abs(kappa) < 1e-12:
            h_vals = payment_times.copy()
            h_expiry = expiry_yrs
        else:
            h_vals = (1.0 - np.exp(-kappa * payment_times)) / kappa
            h_expiry = (1.0 - np.exp(-kappa * expiry_yrs)) / kappa
        delta_h = h_vals - h_expiry
        weighted_delta_h = float(np.sum(actual_freq * dfs * delta_h)) / annuity
        normal_vol = float(np.sqrt(max(zeta * weighted_delta_h**2, 0.0) / expiry_yrs))

    strike = fixed_rate_ann
    if expiry_yrs <= 0.0:
        intrinsic = (
            (forward_swap_rate - strike) if is_payer else (strike - forward_swap_rate)
        )
        price = notional * annuity * max(intrinsic, 0.0)
    else:
        var_x, var_i, cov_ix, psi2 = _lgm_state_moments(ir_model, expiry_yrs)
        slope = cov_ix / var_x if var_x > 0.0 else 0.0
        cond_var = max(var_i - slope * cov_ix, 0.0)

        def swap_value(x: np.ndarray) -> np.ndarray:
            bond_values = np.stack(
                [
                    ir_model.zero_coupon_bond(expiry_yrs, float(t), x)
                    for t in payment_times
                ],
                axis=1,
            )
            annuity_paths = actual_freq * np.sum(bond_values, axis=1)
            value = (1.0 - bond_values[:, -1]) - strike * annuity_paths
            return value if is_payer else -value

        def integrand(x: np.ndarray) -> np.ndarray:
            density = norm.pdf(x, loc=0.0, scale=sigma_x)
            disc_given_x = p_0_expiry * np.exp(
                -slope * x + 0.5 * cond_var - 0.5 * psi2
            )
            return density * disc_given_x * np.maximum(swap_value(x), 0.0)

        sigma_x = float(np.sqrt(var_x)) if var_x > 0.0 else 1.0
        if var_x > 0.0:
            half_width = 14.0 * sigma_x
            x_grid = np.linspace(-half_width, half_width, 401)
            boundary = _first_sign_change(swap_value(x_grid), x_grid)
            breaks = [float(x_grid[0])]
            if np.isfinite(boundary) and x_grid[0] < boundary < x_grid[-1]:
                breaks.append(float(boundary))
            breaks.append(float(x_grid[-1]))

            gl_nodes, gl_weights = leggauss(90)
            total = 0.0
            for left, right in itertools.pairwise(breaks):
                mid = 0.5 * (left + right)
                half = 0.5 * (right - left)
                points = mid + half * gl_nodes
                total += half * float(np.sum(gl_weights * integrand(points)))
            price = notional * total
        else:
            # Zero-variance state: the payoff and discount factor are known.
            state = np.zeros(1, dtype=np.float64)
            payoff = float(np.maximum(swap_value(state), 0.0)[0])
            price = notional * p_0_expiry * np.exp(-0.5 * psi2) * payoff

    return PricingResult(
        price=float(price),
        forward_swap_rate=forward_swap_rate,
        annuity=annuity,
        normal_vol_ann=normal_vol,
        payment_times_yrs=payment_times,
        is_payer=is_payer,
    )


# ---------------------------------------------------------------------------
# Public pricing functions: Interest Rate Cap & Floor
# ---------------------------------------------------------------------------


def _lgm_joint_moments(
    ir_model: LGMModel, x_t: float, i_t: float
) -> tuple[float, float, float, float]:
    """Return ``(var_x, var_i, cov_xi, psi2)`` across two LGM times.

    Returns the moments of the bivariate Gaussian pair ``(x(x_t), I(i_t))``
    where ``x`` is the LGM state at time ``x_t`` and
    ``I(i_t) = int_0^{i_t} exp(-kappa s) x(s) ds`` enters the discount factor
    ``D(0, i_t) = P(0, i_t) exp(-I(i_t) - psi2/2)``:

    * ``var_x = Var[x(x_t)] = zeta(x_t)``
    * ``var_i = Var[I(i_t)]`` (double trapezoid, as
      :func:`_lgm_state_moments`)
    * ``cov_xi = Cov[x(x_t), I(i_t)]``
    * ``psi2 = int_0^{i_t} exp(-2 kappa s) zeta(s) ds``

    The covariance is evaluated as the single integral
    ``Cov = exp(-kappa*x_t) int_0^{i_t} exp(-2 kappa u) M(min(x_t, u)) du``
    with ``M(s) = exp(2 kappa s) zeta(s)``.
    """
    x_t = float(x_t)
    i_t = float(i_t)
    _, var_i, _, psi2 = _lgm_state_moments(ir_model, i_t)
    var_x = float(ir_model.zeta(x_t)) if x_t > 0.0 else 0.0
    if i_t <= 0.0:
        return (var_x, var_i, 0.0, psi2)

    kappa = ir_model.kappa_ann
    grid = np.linspace(0.0, i_t, 601)
    zeta_vals = np.asarray([ir_model.zeta(float(s)) for s in grid], dtype=np.float64)
    m_vals = zeta_vals * np.exp(2.0 * kappa * grid)
    m_min = np.interp(np.minimum(x_t, grid), grid, m_vals)
    integrand = np.exp(-kappa * (x_t + 2.0 * grid)) * m_min
    cov_xi = float(np.trapezoid(integrand, grid))
    return (var_x, var_i, cov_xi, psi2)


def _lgm_caplet_benchmark(
    ir_model: LGMModel,
    reset_yrs: float,
    pay_yrs: float,
    strike_rate_ann: float,
    notional: float,
    is_cap: bool,
) -> tuple[float, float]:
    r"""Compute the exact LGM caplet / floorlet value and forward rate.

    A caplet (floorlet) on :math:`[T_0, T_1]` pays at :math:`T_1`
    :math:`N \tau\,(\pm(L(T_0) - K))^{+}` with
    :math:`L(T_0) = (1/P(T_0,T_1) - 1)/\tau`. For ``reset_yrs <= 0`` the
    index rate is a known fixing and the value is deterministic; otherwise
    the expectation under the model measure is evaluated exactly by 2D
    Gauss-Hermite quadrature over the bivariate Gaussian pair
    ``(x(T_0), I(T_1))`` (see :func:`_lgm_joint_moments`).

    Returns:
        Tuple of ``(price, forward_rate)`` where ``forward_rate`` is the
        initial-curve forward rate of the underlying index.
    """
    tau = pay_yrs - reset_yrs
    p0_pay = float(ir_model.interpolate_discount_factor(pay_yrs))
    forward_rate = (1.0 / max(p0_pay, 1e-18) - 1.0) / max(tau, 1e-18)

    if reset_yrs <= 0.0:
        if is_cap:
            intrinsic = max(forward_rate - strike_rate_ann, 0.0)
        else:
            intrinsic = max(strike_rate_ann - forward_rate, 0.0)
        price = notional * tau * intrinsic * p0_pay
        return (float(price), forward_rate)

    var_x, var_i, cov_xi, psi2 = _lgm_joint_moments(ir_model, reset_yrs, pay_yrs)
    correlation = min(
        max(cov_xi / max(np.sqrt(var_x * var_i), 1e-300), -1.0 + 1e-12),
        1.0 - 1e-12,
    )
    nodes, weights = hermgauss(32)
    z1, z2 = np.meshgrid(nodes, nodes)
    weight_xy = np.outer(weights, weights).ravel() / np.pi
    x = z1.ravel() * np.sqrt(2.0 * var_x)
    i_paths = (cov_xi / max(var_x, 1e-300)) * x + z2.ravel() * np.sqrt(
        2.0 * var_i * (1.0 - correlation**2)
    )
    discount = p0_pay * np.exp(-i_paths - 0.5 * psi2)
    p_c = ir_model.zero_coupon_bond(reset_yrs, pay_yrs, x)
    libor = (1.0 / np.maximum(p_c, 1e-18) - 1.0) / tau
    if is_cap:
        payoff = np.maximum(libor - strike_rate_ann, 0.0)
    else:
        payoff = np.maximum(strike_rate_ann - libor, 0.0)
    price = notional * tau * float(np.sum(weight_xy * discount * payoff))
    return (float(price), forward_rate)


def benchmark_price_cap_floor(
    model: InterestRateModel | LGMParams,
    last_maturity_yrs: float,
    strike_rate_ann: float,
    direction: str = "cap",
    notional: float = 1.0,
    start_yrs: float = 0.0,
    freq_yrs: float = 0.25,
) -> PricingResult:
    r"""Analytical benchmark pricing for an interest rate cap / floor.

    A cap (floor) is a portfolio of caplets (floorlets), each being a
    call (put) on the realised simple rate :math:`L(T_i)` over
    :math:`[T_i, T_{i+1}]` with payoff ``N tau (L(T_i) - K)^+`` settled at
    :math:`T_{i+1}`. For LGM models every caplet is priced exactly by
    :func:`_lgm_caplet_benchmark` (2D Gauss-Hermite on the bivariate-Gaussian
    state pair ``(x(T_i), I(T_{i+1}))``); the cap price is the sum of its
    caplets.

    Args:
        model: An :class:`~xvasim.models.ir.lgm.LGMModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams`.
        last_maturity_yrs: Payment date of the final caplet in years.
        strike_rate_ann: Annualised strike rate :math:`K`.
        direction: ``'cap'`` (calls on the index) or ``'floor'`` (puts).
        notional: Notional amount (default: 1.0).
        start_yrs: First caplet reset date in years (default 0).
        freq_yrs: Caplet spacing in years, equal to the index tenor
            (default 0.25, quarterly).

    Returns:
        :class:`PricingResult` containing ``price``, ``caplet_prices``,
        ``caplet_reset_times_yrs``, ``forward_rates`` and ``direction``.

    Raises:
        ValueError: If the model is not LGM or the inputs are invalid.
    """
    ir_model = _get_ir_model(model)
    is_cap = _resolve_cap_floor_direction(direction)
    last = float(last_maturity_yrs)
    start = float(start_yrs)
    freq = float(freq_yrs)
    _validate_cap_floor_inputs(last, strike_rate_ann, start, freq)

    if not isinstance(ir_model, LGMModel):
        msg = (
            "benchmark_price_cap_floor currently supports LGM models (or "
            "LGMParams); use price_cap_floor for Monte Carlo pricing instead."
        )
        raise ValueError(msg)

    n_periods = max(1, round((last - start) / freq))
    actual_freq = (last - start) / n_periods
    times = np.array([start + actual_freq * k for k in range(n_periods + 1)])
    dfs0 = np.array(
        [float(ir_model.interpolate_discount_factor(t)) for t in times],
        dtype=np.float64,
    )
    forward_rates = (dfs0[:-1] / np.maximum(dfs0[1:], 1e-18) - 1.0) / actual_freq

    caplet_prices = []
    total = 0.0
    for k in range(n_periods):
        price_k, _ = _lgm_caplet_benchmark(
            ir_model,
            float(times[k]),
            float(times[k + 1]),
            strike_rate_ann,
            notional,
            is_cap,
        )
        caplet_prices.append(price_k)
        total += price_k

    return PricingResult(
        price=total,
        caplet_prices=np.asarray(caplet_prices, dtype=np.float64),
        caplet_reset_times_yrs=times[:-1],
        caplet_pay_times_yrs=times[1:],
        forward_rates=forward_rates,
        direction="cap" if is_cap else "floor",
        notional=notional,
    )


def price_cap_floor(
    model: InterestRateModel | LGMParams,
    last_maturity_yrs: float,
    strike_rate_ann: float,
    direction: str = "cap",
    notional: float = 1.0,
    start_yrs: float = 0.0,
    freq_yrs: float = 0.25,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price an interest rate cap / floor by Monte Carlo under any IR model.

    A cap (floor) on :math:`[T_i, T_{i+1}]` index couples pays at
    :math:`T_{i+1}` the caplet (floorlet) payoff
    :math:`N\,\tau\,(L(T_i) - K)^{+}` (:math:`(K - L(T_i))^{+}`) where
    :math:`L(T_i) = (1/P(T_i,T_{i+1}) - 1)/\tau` is the simple index rate
    observed at the reset date :math:`T_i`. The first caplet is excluded
    from the simulation only when its reset date lies at or before today,
    in which case its rate is a known fixing.

    For LGM models the result also carries the exact analytical benchmark
    (:func:`benchmark_price_cap_floor`).

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        last_maturity_yrs: Payment date of the final caplet in years.
        strike_rate_ann: Annualised strike rate :math:`K`.
        direction: ``'cap'`` raises the index rate, ``'floor'`` decreases it.
        notional: Notional amount (default: 1.0).
        start_yrs: First caplet reset date in years (default 0).
        freq_yrs: Caplet spacing in years, equal to the index tenor
            (default 0.25, quarterly).
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, computes the exact analytical price (LGM models only).
        n_steps_per_year: Number of simulation steps per year (for MC).
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error``,
        ``analytical_benchmark_price`` (LGM only), ``caplet_prices``,
        ``caplet_reset_times_yrs`` and ``forward_rates``.

    Raises:
        ValueError: If the inputs are invalid.
    """
    ir_model = _get_ir_model(model)
    is_cap = _resolve_cap_floor_direction(direction)
    last = float(last_maturity_yrs)
    start = float(start_yrs)
    freq = float(freq_yrs)
    _validate_cap_floor_inputs(last, strike_rate_ann, start, freq)

    n_periods = max(1, round((last - start) / freq))
    actual_freq = (last - start) / n_periods
    times = np.array([start + actual_freq * k for k in range(n_periods + 1)])
    dfs0 = np.array(
        [float(ir_model.interpolate_discount_factor(t)) for t in times],
        dtype=np.float64,
    )
    forward_rates = (dfs0[:-1] / np.maximum(dfs0[1:], 1e-18) - 1.0) / actual_freq

    base_result: dict[str, typing.Any] = {
        "caplet_reset_times_yrs": times[:-1],
        "caplet_pay_times_yrs": times[1:],
        "forward_rates": forward_rates,
        "direction": "cap" if is_cap else "floor",
        "notional": notional,
    }

    is_lgm = isinstance(ir_model, LGMModel)

    def _caplet_price_k(
        reset: float,
        pay: float,
        index_rate: np.ndarray,
        df_pay: np.ndarray,
    ) -> np.ndarray:
        if is_cap:
            payoff = np.maximum(index_rate - strike_rate_ann, 0.0)
        else:
            payoff = np.maximum(strike_rate_ann - index_rate, 0.0)
        return notional * actual_freq * payoff * df_pay

    if n_paths is None:
        if not is_lgm:
            msg = (
                "Analytical cap/floor pricing currently supports LGM models "
                "(or LGMParams); pass n_paths to use Monte Carlo pricing "
                "instead."
            )
            raise ValueError(msg)
        caplet_prices = []
        total = 0.0
        for k in range(n_periods):
            price_k, _ = _lgm_caplet_benchmark(
                ir_model,
                float(times[k]),
                float(times[k + 1]),
                strike_rate_ann,
                notional,
                is_cap,
            )
            caplet_prices.append(price_k)
            total += price_k
        base_result["caplet_prices"] = np.asarray(caplet_prices, dtype=np.float64)
        return PricingResult(price=total, **base_result)

    n_steps = max(int(np.ceil(last * n_steps_per_year)), 2)
    sim_times = np.linspace(0.0, last, n_steps + 1)
    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )
    df_paths = ir_model.discount_path(sim_times, x_paths)

    idx_pay = [int(np.argmin(np.abs(sim_times - float(t)))) for t in times[1:]]
    pv_paths = np.zeros(n_paths, dtype=np.float64)
    caplet_pv = np.zeros(n_periods, dtype=np.float64)
    for k in range(n_periods):
        reset = float(times[k])
        pay = float(times[k + 1])
        if reset <= 0.0:
            index_rate = np.full(n_paths, forward_rates[k], dtype=np.float64)
            contrib = _caplet_price_k(reset, pay, index_rate, np.full(n_paths, 1.0))
            contrib = contrib * float(dfs0[k + 1])
        else:
            idx_reset = int(np.argmin(np.abs(sim_times - reset)))
            p_mat = ir_model.zero_coupon_bond(reset, pay, x_paths[:, idx_reset])
            index_rate = (1.0 / np.maximum(p_mat, 1e-18) - 1.0) / actual_freq
            contrib = _caplet_price_k(
                reset, pay, index_rate, df_paths[:, idx_pay[k]]
            )
        pv_paths += contrib
        caplet_pv[k] = float(np.mean(contrib))

    price_mc = float(np.mean(pv_paths))
    std_error = float(np.std(pv_paths, ddof=1) / np.sqrt(n_paths))
    base_result["caplet_prices"] = caplet_pv

    result = PricingResult(
        price=price_mc,
        std_error=std_error,
        **base_result,
    )
    if is_lgm:
        total = 0.0
        for k in range(n_periods):
            price_k, _ = _lgm_caplet_benchmark(
                ir_model,
                float(times[k]),
                float(times[k + 1]),
                strike_rate_ann,
                notional,
                is_cap,
            )
            total += price_k
        result["analytical_benchmark_price"] = total
    return result


def _resolve_cap_floor_direction(direction: str) -> bool:
    """Resolve a cap/floor ``direction`` string to the cap flag."""
    if isinstance(direction, str):
        resolved = direction.strip().lower()
        if resolved not in ("cap", "floor"):
            msg = f"direction must be 'cap' or 'floor', got {direction!r}"
            raise ValueError(msg)
        return resolved == "cap"
    msg = f"direction must be a str, got {type(direction).__name__}"
    raise TypeError(msg)


def _validate_cap_floor_inputs(
    last_maturity_yrs: float,
    strike_rate_ann: float,
    start_yrs: float,
    freq_yrs: float,
) -> None:
    """Validate the shared cap/floor pricing inputs."""
    if last_maturity_yrs <= start_yrs:
        raise ValueError(
            "last_maturity_yrs must be strictly greater than start_yrs."
        )
    if strike_rate_ann < 0.0:
        raise ValueError("strike_rate_ann must be non-negative.")
    if start_yrs < 0.0:
        raise ValueError("start_yrs must be non-negative.")
    if freq_yrs <= 0.0:
        raise ValueError("freq_yrs must be strictly positive.")


# ---------------------------------------------------------------------------
# Public pricing functions: STIR Interest Rate Future
# ---------------------------------------------------------------------------


def benchmark_price_stir_future(
    model: InterestRateModel | LGMParams,
    maturity_yrs: float,
    index_tenor_yrs: float = 0.25,
    notional: float = 1.0,
) -> PricingResult:
    r"""Analytical benchmark pricing for a STIR (short-term) rate future.

    A STIR future on the :math:`\tau`-year index :math:`[T, T+\tau]` quotes
    :math:`100\,(1 - 1/T\sum_{i} L(T_i))`; at valuation date the future price
    is :math:`\texttt{future} = 100\,(1 - E[L])` under the model measure,
    where :math:`L = (1/P(T,T+\tau) - 1)/\tau` is the realised simple index
    rate. For LGM models ``P(T,T+\tau)(x)`` is available in closed form, so
    :math:`E[L]` is evaluated exactly by 1D Gauss-Hermite quadrature over
    ``x(T) ~ N(0, zeta(T))``. The reported convexity adjustment is
    ``E[L] - F(0;T,T+tau)`` with ``F`` the initial-curve forward rate.

    Args:
        model: An :class:`~xvasim.models.ir.lgm.LGMModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams`.
        maturity_yrs: Future maturity / index fixing date :math:`T` in years.
        index_tenor_yrs: Index tenor :math:`\tau` in years (default 0.25).
        notional: Futures notional (multiplies the P&L per index point).

    Returns:
        :class:`PricingResult` containing ``price`` (futures quote in points),
        ``expected_rate_ann``, ``forward_rate_ann`` and
        ``convexity_adjustment_ann``.

    Raises:
        ValueError: If the model is not LGM or the inputs are invalid.
    """
    ir_model = _get_ir_model(model)
    maturity = float(maturity_yrs)
    tenor = float(index_tenor_yrs)
    if maturity < 0.0:
        raise ValueError("maturity_yrs must be non-negative.")
    if tenor <= 0.0:
        raise ValueError("index_tenor_yrs must be strictly positive.")

    if not isinstance(ir_model, LGMModel):
        msg = (
            "benchmark_price_stir_future currently supports LGM models (or "
            "LGMParams); use price_stir_future for Monte Carlo pricing instead."
        )
        raise ValueError(msg)

    p0_mat = float(ir_model.interpolate_discount_factor(maturity))
    p0_end = float(ir_model.interpolate_discount_factor(maturity + tenor))
    forward_rate = (p0_mat / max(p0_end, 1e-18) - 1.0) / tenor

    if maturity <= 0.0:
        expected_rate = forward_rate
    else:
        var_x = float(ir_model.zeta(maturity))
        nodes, weights = hermgauss(32)
        x = nodes * np.sqrt(2.0 * var_x)
        p_c = ir_model.zero_coupon_bond(maturity, maturity + tenor, x)
        libor = (1.0 / np.maximum(p_c, 1e-18) - 1.0) / tenor
        expected_rate = float(np.sum((weights / np.sqrt(np.pi)) * libor))

    price = 100.0 * (1.0 - expected_rate)
    return PricingResult(
        price=price,
        expected_rate_ann=expected_rate,
        forward_rate_ann=forward_rate,
        convexity_adjustment_ann=expected_rate - forward_rate,
        maturity_yrs=maturity,
        index_tenor_yrs=tenor,
        notional=notional,
    )


def price_stir_future(
    model: InterestRateModel | LGMParams,
    maturity_yrs: float,
    index_tenor_yrs: float = 0.25,
    notional: float = 1.0,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price a STIR (short-term) rate future by Monte Carlo under any IR model.

    The future price is the model-measure expectation of the index quote,
    :math:`\texttt{future} = 100\,(1 - E[L])`, with
    :math:`L = (1/P(T,T+\tau) - 1)/\tau` evaluated from the simulated path
    states at :math:`T`. No discounting applies (daily mark-to-market), so
    the Monte Carlo estimator is the plain path average of ``L``.

    For LGM models the result also carries the exact analytical benchmark
    (:func:`benchmark_price_stir_future`).

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        maturity_yrs: Future maturity / index fixing date :math:`T` in years.
        index_tenor_yrs: Index tenor :math:`\tau` in years (default 0.25).
        notional: Futures notional (multiplies the P&L per index point).
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, computes the exact analytical price (LGM models only).
        n_steps_per_year: Number of simulation steps per year (for MC).
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing ``price`` (futures quote in points),
        ``std_error``, ``expected_rate_ann``, ``forward_rate_ann``,
        ``convexity_adjustment_ann`` and (for LGM models)
        ``analytical_benchmark_price``.

    Raises:
        ValueError: If the inputs are invalid.
    """
    ir_model = _get_ir_model(model)
    maturity = float(maturity_yrs)
    tenor = float(index_tenor_yrs)
    if maturity < 0.0:
        raise ValueError("maturity_yrs must be non-negative.")
    if tenor <= 0.0:
        raise ValueError("index_tenor_yrs must be strictly positive.")

    p0_mat = float(ir_model.interpolate_discount_factor(maturity))
    p0_end = float(ir_model.interpolate_discount_factor(maturity + tenor))
    forward_rate = (p0_mat / max(p0_end, 1e-18) - 1.0) / tenor
    is_lgm = isinstance(ir_model, LGMModel)

    if maturity <= 0.0 or n_paths is None:
        if n_paths is None and not is_lgm:
            msg = (
                "Analytical STIR pricing currently supports LGM models (or "
                "LGMParams); pass n_paths to use Monte Carlo pricing instead."
            )
            raise ValueError(msg)
        if maturity <= 0.0:
            expected_rate = forward_rate
        elif isinstance(ir_model, LGMModel):
            var_x = float(ir_model.zeta(maturity))
            nodes, weights = hermgauss(32)
            x = nodes * np.sqrt(2.0 * var_x)
            p_c = ir_model.zero_coupon_bond(maturity, maturity + tenor, x)
            libor = (1.0 / np.maximum(p_c, 1e-18) - 1.0) / tenor
            expected_rate = float(np.sum((weights / np.sqrt(np.pi)) * libor))
        else:
            expected_rate = forward_rate
        price = 100.0 * (1.0 - expected_rate)
        base_result: dict[str, typing.Any] = {
            "expected_rate_ann": expected_rate,
            "forward_rate_ann": forward_rate,
            "convexity_adjustment_ann": 0.0,
            "maturity_yrs": maturity,
            "index_tenor_yrs": tenor,
            "notional": notional,
        }
        if is_lgm:
            base_result["analytical_benchmark_price"] = price
        return PricingResult(price=price, std_error=0.0, **base_result)

    horizon = maturity + tenor
    n_steps = max(int(np.ceil(horizon * n_steps_per_year)), 2)
    sim_times = np.linspace(0.0, horizon, n_steps + 1)
    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )
    idx_mat = int(np.argmin(np.abs(sim_times - maturity)))
    p_mat = ir_model.zero_coupon_bond(maturity, maturity + tenor, x_paths[:, idx_mat])
    l_paths = (1.0 / np.maximum(p_mat, 1e-18) - 1.0) / tenor

    expected_rate = float(np.mean(l_paths))
    std_error_rate = float(np.std(l_paths, ddof=1) / np.sqrt(n_paths))
    price = 100.0 * (1.0 - expected_rate)
    std_error = 100.0 * std_error_rate

    result = PricingResult(
        price=price,
        std_error=std_error,
        expected_rate_ann=expected_rate,
        forward_rate_ann=forward_rate,
        convexity_adjustment_ann=expected_rate - forward_rate,
        maturity_yrs=maturity,
        index_tenor_yrs=tenor,
        notional=notional,
    )
    if is_lgm:
        bench = benchmark_price_stir_future(
            model=ir_model,
            maturity_yrs=maturity,
            index_tenor_yrs=tenor,
            notional=notional,
        )
        result["analytical_benchmark_price"] = float(bench["price"])
    return result


# ---------------------------------------------------------------------------
# Public pricing functions: Bermudan swaption
# ---------------------------------------------------------------------------


def _bermudan_payment_schedule(
    exercise_times_yrs: np.ndarray,
    swap_maturity_yrs: float,
    pay_freq_yrs: float,
) -> np.ndarray:
    """Build the co-terminal fixed-leg payment schedule of a Bermudan swap.

    The schedule starts one payment period after the first exercise date and
    runs to the swap maturity at ``pay_freq_yrs`` intervals (the final date is
    snapped exactly onto ``swap_maturity_yrs``).
    """
    start = float(exercise_times_yrs[0])
    n_periods = max(round((swap_maturity_yrs - start) / pay_freq_yrs), 1)
    schedule = start + pay_freq_yrs * np.arange(1, n_periods + 1, dtype=np.float64)
    schedule[-1] = swap_maturity_yrs
    return np.asarray(schedule, dtype=np.float64)


def _validate_bermudan_inputs(
    exercise_times_yrs: typing.Sequence[float] | np.ndarray,
    swap_maturity_yrs: float,
    pay_freq_yrs: float,
) -> np.ndarray:
    """Validate and normalise the Bermudan exercise / schedule inputs."""
    exercise_times = np.asarray(exercise_times_yrs, dtype=np.float64)
    if exercise_times.ndim != 1 or exercise_times.size == 0:
        msg = "exercise_times_yrs must be a non-empty 1-D sequence of dates."
        raise ValueError(msg)
    if np.any(np.diff(exercise_times) <= 0.0):
        msg = "exercise_times_yrs must be strictly increasing."
        raise ValueError(msg)
    if float(exercise_times[0]) <= 0.0:
        msg = "exercise_times_yrs must all be strictly positive."
        raise ValueError(msg)
    if swap_maturity_yrs <= float(exercise_times[-1]):
        msg = "swap_maturity_yrs must be strictly after the final exercise date."
        raise ValueError(msg)
    if pay_freq_yrs <= 0.0:
        msg = "pay_freq_yrs must be strictly positive."
        raise ValueError(msg)
    return exercise_times


def _lgm_forward_measure_drift(
    ir_model: LGMModel,
    start_yrs: float,
    end_yrs: float,
    forward_maturity_yrs: float,
) -> float:
    r"""Deterministic drift of the LGM state under a rolling T-forward measure.

    Over one exercise interval :math:`[T_i, T_{i+1}]` the LGM state follows

    .. math::
        dx = \bigl(-\kappa x + \gamma(s)\bigr)\,ds + \sigma(s)\,dW^{T_{i+1}},
        \qquad
        \gamma(s) = -\,\sigma(s)^2\bigl(H(T_{i+1}) - H(s)\bigr),

    under the :math:`T_{i+1}`-forward measure (numeraire :math:`P(\cdot,
    T_{i+1})`). This function returns the induced deterministic drift

    .. math::
        \int_{T_i}^{T_{i+1}} e^{-\kappa (T_{i+1}-s)} \gamma(s)\,ds .
    """
    start = start_yrs
    end = end_yrs
    if end <= start:
        return 0.0
    kappa = ir_model.kappa_ann
    grid = np.linspace(start, end, 601)
    sigma = np.asarray(
        [ir_model.sigma_at(float(s)) for s in grid], dtype=np.float64
    )
    h_forward = float(ir_model.h_function(forward_maturity_yrs))
    h_vals = np.asarray(ir_model.h_function(grid), dtype=np.float64)
    gamma = -(sigma**2) * (h_forward - h_vals)
    return float(np.trapezoid(np.exp(-kappa * (end - grid)) * gamma, grid))


def _first_sign_change(values: np.ndarray, grid: np.ndarray) -> float:
    """Return the first grid location where *values* crosses zero.

    Linear interpolation is used between the two bracketing grid points. If no
    sign change is present ``nan`` is returned.
    """
    signs = np.sign(values)
    changes = np.where(np.diff(signs) != 0)[0]
    if changes.size == 0:
        return float("nan")
    i = int(changes[0])
    x0, x1 = float(grid[i]), float(grid[i + 1])
    y0, y1 = float(values[i]), float(values[i + 1])
    if y1 == y0:
        return x0
    return x0 - y0 * (x1 - x0) / (y1 - y0)


def _lgm_bermudan_benchmark(
    ir_model: LGMModel,
    exercise_times: np.ndarray,
    payment_times: np.ndarray,
    fixed_rate_ann: float,
    notional: float,
    is_payer: bool,
    n_grid: int,
    n_quad: int,
) -> PricingResult:
    r"""Exact LGM Bermudan swaption price via state-space backward induction.

    On each exercise date :math:`T_i` the value function is a function of the
    Markovian LGM state :math:`x(T_i)`. Backward induction propagates

    .. math::
        G_i(x) = \max\Bigl(\text{exercise}_i(x),\;
        P(T_i,T_{i+1})(x)\,\mathbb{E}^{T_{i+1}}\!\bigl[G_{i+1}(x(T_{i+1}))
        \,\big|\, x\bigr]\Bigr)

    using the exact Gaussian transition of the state under the rolling
    :math:`T_{i+1}`-forward measure (Gauss-Hermite quadrature) and the
    closed-form LGM bond prices. The continuation value is a Gaussian
    smoother of the (kinked) next-step value, hence smooth; the final
    expectation at :math:`T_1` is integrated with a kink-aware
    Gauss-Legendre split around the exercise boundary.
    """
    kappa = ir_model.kappa_ann
    ex = np.asarray(exercise_times, dtype=np.float64)
    pay = np.asarray(payment_times, dtype=np.float64)
    t_final = float(pay[-1])
    accrual_grid = np.concatenate(([float(ex[0])], pay))
    tau = np.diff(accrual_grid)
    n_exercise = ex.size

    quad_nodes, quad_weights = hermgauss(n_quad)
    quad_nodes = quad_nodes * np.sqrt(2.0)
    quad_weights = quad_weights / np.sqrt(np.pi)

    var_max = max(
        [ir_model.zeta(float(t)) for t in ex] + [1e-30]
    )
    half_width = 14.0 * np.sqrt(var_max)
    x_grid = np.linspace(-half_width, half_width, n_grid)

    def swap_value(time_yrs: float, x: np.ndarray) -> np.ndarray:
        active = np.where(pay > time_yrs + 1e-12)[0]
        annuity = np.zeros_like(x)
        for j in active:
            annuity += tau[j] * ir_model.zero_coupon_bond(
                time_yrs, float(pay[j]), x
            )
        bond_final = ir_model.zero_coupon_bond(time_yrs, t_final, x)
        value = (1.0 - bond_final) - fixed_rate_ann * annuity
        return value if is_payer else -value

    def continuation(
        time_yrs: float,
        x: np.ndarray,
        next_time_yrs: float,
        next_spline: CubicSpline,
    ) -> np.ndarray:
        delta = next_time_yrs - time_yrs
        drift = _lgm_forward_measure_drift(
            ir_model, time_yrs, next_time_yrs, next_time_yrs
        )
        cond_var = max(
            ir_model.zeta(next_time_yrs)
            - np.exp(-2.0 * kappa * delta) * ir_model.zeta(time_yrs),
            0.0,
        )
        base = x * np.exp(-kappa * delta) + drift
        smoothed = np.zeros_like(x)
        for node, weight in zip(quad_nodes, quad_weights, strict=True):
            smoothed += weight * next_spline(base + np.sqrt(cond_var) * node)
        interval_bond = ir_model.zero_coupon_bond(time_yrs, next_time_yrs, x)
        return interval_bond * smoothed

    nxt_spline: CubicSpline | None = None
    value_splines: list[CubicSpline] = []
    exercise_boundary = np.full(n_exercise, np.nan, dtype=np.float64)
    for i in range(n_exercise - 1, -1, -1):
        t_i = float(ex[i])
        swap_grid = swap_value(t_i, x_grid)
        exercise = np.maximum(swap_grid, 0.0)
        if nxt_spline is None:
            value_grid = exercise
            exercise_boundary[i] = _first_sign_change(swap_grid, x_grid)
        else:
            cont_grid = continuation(t_i, x_grid, float(ex[i + 1]), nxt_spline)
            value_grid = np.maximum(exercise, cont_grid)
            exercise_boundary[i] = _first_sign_change(
                swap_grid - cont_grid, x_grid
            )
        nxt_spline = CubicSpline(x_grid, value_grid, extrapolate=True)
        value_splines.insert(0, nxt_spline)

    t_first = float(ex[0])
    var_x, var_i, cov_ix, psi2 = _lgm_state_moments(ir_model, t_first)
    slope = cov_ix / var_x if var_x > 0.0 else 0.0
    cond_var_first = max(var_i - slope * cov_ix, 0.0)
    p_first = float(ir_model.interpolate_discount_factor(t_first))
    sigma_first = np.sqrt(var_x) if var_x > 0.0 else 1.0

    def value_first(x: np.ndarray) -> np.ndarray:
        exercise = np.maximum(swap_value(t_first, x), 0.0)
        if n_exercise == 1:
            return exercise
        cont = continuation(t_first, x, float(ex[1]), value_splines[1])
        return np.maximum(exercise, cont)

    def integrand(x: np.ndarray) -> np.ndarray:
        density = norm.pdf(x, loc=0.0, scale=sigma_first)
        disc_given_x = p_first * np.exp(
            -slope * x + 0.5 * cond_var_first - 0.5 * psi2
        )
        return density * disc_given_x * value_first(x)

    breaks = [float(x_grid[0])]
    boundary_first = float(exercise_boundary[0])
    if np.isfinite(boundary_first) and x_grid[0] < boundary_first < x_grid[-1]:
        breaks.append(boundary_first)
    breaks.append(float(x_grid[-1]))

    gl_nodes, gl_weights = leggauss(90)
    total = 0.0
    for left, right in itertools.pairwise(breaks):
        mid = 0.5 * (left + right)
        half = 0.5 * (right - left)
        points = mid + half * gl_nodes
        total += half * float(np.sum(gl_weights * integrand(points)))

    return PricingResult(
        price=notional * total,
        exercise_times_yrs=ex,
        exercise_boundary_state=exercise_boundary,
        payment_times_yrs=pay,
        is_payer=is_payer,
    )


def _lsm_design(
    state: np.ndarray, swap_i: np.ndarray
) -> np.ndarray:
    """Quadratic least-squares design matrix in the state and swap value."""
    return np.column_stack(
        (np.ones_like(swap_i), swap_i, swap_i**2, state, state**2)
    )


def _lsm_fit_policy(
    swap_values: np.ndarray,
    state_paths: np.ndarray,
    df_paths: np.ndarray,
    ex_idx: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Fit Longstaff-Schwartz exercise policy on a set of Monte Carlo paths.

    Returns one ``(coefficients, scales)`` pair per exercise date (``None``
    when no continuation regression could be formed). The regression target is
    the path-wise future cashflow discounted back to the current exercise date.
    """
    n_paths, n_exercise = swap_values.shape
    cashflow = np.zeros(n_paths, dtype=np.float64)
    cash_idx = np.full(n_paths, -1, dtype=int)
    last = n_exercise - 1
    immediate_last = swap_values[:, last] > 0.0
    cashflow[immediate_last] = swap_values[immediate_last, last]
    cash_idx[immediate_last] = ex_idx[last]

    policy: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_exercise
    for i in range(n_exercise - 2, -1, -1):
        immediate = np.where(swap_values[:, i] > 0.0)[0]
        cont = np.zeros(immediate.size, dtype=np.float64)
        if immediate.size and bool((cash_idx[immediate] >= 0).any()):
            has_future = cash_idx[immediate] >= 0
            sel = immediate[has_future]
            disc = df_paths[sel, cash_idx[sel]] / df_paths[sel, ex_idx[i]]
            target = cashflow[sel] * disc
            design = _lsm_design(state_paths[sel, ex_idx[i]], swap_values[sel, i])
            # Scale (but do not centre) columns to improve conditioning while
            # preserving an intercept.
            scale = design.std(axis=0)
            scale = np.where(scale < 1e-300, 1.0, scale)
            scaled = design / scale
            coeff, *_ = np.linalg.lstsq(scaled, target, rcond=None)
            policy[i] = (coeff, scale)
            cont[has_future] = scaled @ coeff
        exercise_now = immediate[swap_values[immediate, i] > cont]
        cashflow[exercise_now] = swap_values[exercise_now, i]
        cash_idx[exercise_now] = ex_idx[i]
    return policy


def _lsm_value_policy(
    swap_values: np.ndarray,
    state_paths: np.ndarray,
    df_paths: np.ndarray,
    ex_idx: np.ndarray,
    policy: list[tuple[np.ndarray, np.ndarray] | None],
    notional: float,
) -> np.ndarray:
    """Value a fitted exercise policy on an independent set of paths.

    Returns the path-wise discounted cashflows (a valid lower-bound estimator
    of the Bermudan value).
    """
    n_paths, n_exercise = swap_values.shape
    cashflow = np.zeros(n_paths, dtype=np.float64)
    cash_idx = np.full(n_paths, -1, dtype=int)
    last = n_exercise - 1
    immediate_last = swap_values[:, last] > 0.0
    cashflow[immediate_last] = swap_values[immediate_last, last]
    cash_idx[immediate_last] = ex_idx[last]

    for i in range(n_exercise - 2, -1, -1):
        immediate = np.where(swap_values[:, i] > 0.0)[0]
        if immediate.size == 0:
            continue
        entry = policy[i]
        if entry is None:
            cont = np.zeros(immediate.size, dtype=np.float64)
        else:
            coeff, scale = entry
            design = _lsm_design(
                state_paths[immediate, ex_idx[i]], swap_values[immediate, i]
            )
            cont = (design / scale) @ coeff
        exercise_now = immediate[swap_values[immediate, i] > cont]
        cashflow[exercise_now] = swap_values[exercise_now, i]
        cash_idx[exercise_now] = ex_idx[i]

    alive = cash_idx >= 0
    pv = np.zeros(n_paths, dtype=np.float64)
    rows = np.arange(n_paths)[alive]
    pv[alive] = cashflow[alive] * df_paths[rows, cash_idx[alive]] * notional
    return pv


def _bermudan_lsm_price(
    ir_model: InterestRateModel,
    exercise_times: np.ndarray,
    payment_times: np.ndarray,
    fixed_rate_ann: float,
    notional: float,
    is_payer: bool,
    n_paths: int,
    n_steps_per_year: int,
    seed: int | None,
    random_type: RandomSequenceType | str,
    scramble: bool,
) -> PricingResult:
    """Longstaff-Schwartz least-squares Monte Carlo Bermudan swaption price.

    Model-agnostic: it only relies on the model's ``simulate_paths``,
    ``discount_path`` and ``zero_coupon_bond`` interfaces. To avoid the
    in-sample look-ahead bias of least-squares Monte Carlo, the continuation
    policy is regressed on the first half of the paths and the resulting
    stopping rule is then valued on the (independent) second half. The
    reported price is therefore a genuine lower bound (the true price uses the
    optimal stopping rule).
    """
    ex = np.asarray(exercise_times, dtype=np.float64)
    pay = np.asarray(payment_times, dtype=np.float64)
    t_final = float(pay[-1])
    accrual_grid = np.concatenate(([float(ex[0])], pay))
    tau = np.diff(accrual_grid)
    n_exercise = ex.size

    n_steps = max(int(np.ceil(t_final * n_steps_per_year)), 2)
    sim_times = np.linspace(0.0, t_final, n_steps + 1)
    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )
    df_paths = ir_model.discount_path(sim_times, x_paths)
    ex_idx = np.array(
        [int(np.argmin(np.abs(sim_times - float(t)))) for t in ex], dtype=int
    )

    swap_val = np.empty((n_paths, n_exercise), dtype=np.float64)
    for i in range(n_exercise):
        t_i = float(ex[i])
        state = x_paths[:, ex_idx[i]]
        active = np.where(pay > t_i + 1e-12)[0]
        annuity = np.zeros(n_paths, dtype=np.float64)
        for j in active:
            annuity += tau[j] * ir_model.zero_coupon_bond(
                t_i, float(pay[j]), state
            )
        bond_final = ir_model.zero_coupon_bond(t_i, t_final, state)
        value = (1.0 - bond_final) - fixed_rate_ann * annuity
        swap_val[:, i] = value if is_payer else -value

    n_train = max(n_paths // 2, 1)
    train = slice(0, n_train)
    test = slice(n_train, n_paths)
    # Cross-fitting: fit the stopping policy on each half and value it on the
    # other, then pool the (independent) out-of-sample cashflows. This avoids
    # the look-ahead bias of in-sample least-squares Monte Carlo while still
    # using every path for valuation.
    policy_train = _lsm_fit_policy(
        swap_val[train], x_paths[train], df_paths[train], ex_idx
    )
    policy_test = _lsm_fit_policy(
        swap_val[test], x_paths[test], df_paths[test], ex_idx
    )
    pv_test = _lsm_value_policy(
        swap_val[test], x_paths[test], df_paths[test], ex_idx, policy_train,
        notional,
    )
    pv_train = _lsm_value_policy(
        swap_val[train], x_paths[train], df_paths[train], ex_idx, policy_test,
        notional,
    )
    pv = np.concatenate((pv_train, pv_test))
    price = float(np.mean(pv))
    std_error = float(np.std(pv, ddof=1) / np.sqrt(pv.size))
    return PricingResult(
        price=price,
        std_error=std_error,
        is_payer=is_payer,
        exercise_times_yrs=ex,
        payment_times_yrs=pay,
    )


def benchmark_price_bermudan_swaption(
    model: InterestRateModel | LGMParams,
    exercise_times_yrs: typing.Sequence[float] | np.ndarray,
    swap_maturity_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    is_payer: bool = True,
    n_grid: int = 4001,
    n_quad: int = 80,
) -> PricingResult:
    r"""Analytical benchmark pricing for a co-terminal Bermudan swaption.

    The swaption may be exercised on any date in ``exercise_times_yrs`` into a
    receiver/payer swap whose fixed leg pays at ``pay_freq_yrs`` intervals up
    to ``swap_maturity_yrs`` (all exercises are co-terminal). The price is
    computed exactly under an LGM model by state-space backward induction (see
    :func:`_lgm_bermudan_benchmark`); a single exercise date reduces to the
    European swaption.

    Args:
        model: An :class:`~xvasim.models.ir.lgm.LGMModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams`.
        exercise_times_yrs: Strictly increasing exercise dates in years.
        swap_maturity_yrs: Final maturity of the underlying swap.
        fixed_rate_ann: Annualised fixed rate of the underlying swap.
        pay_freq_yrs: Fixed-leg payment frequency in years (default: 0.5).
        notional: Notional amount (default: 1.0).
        is_payer: True for a payer swaption, False for a receiver swaption.
        n_grid: Number of state-grid nodes for the backward induction.
        n_quad: Gauss-Hermite nodes per continuation quadrature.

    Returns:
        :class:`PricingResult` containing ``price``, ``exercise_times_yrs``,
        ``exercise_boundary_state`` (critical state per exercise date),
        ``payment_times_yrs`` and ``is_payer``.

    Raises:
        ValueError: If the inputs are invalid or the model is not LGM.
    """
    ir_model = _get_ir_model(model)
    if not isinstance(ir_model, LGMModel):
        msg = (
            "benchmark_price_bermudan_swaption currently supports LGM models "
            "(or LGMParams); use price_bermudan_swaption for Monte Carlo "
            "pricing instead."
        )
        raise ValueError(msg)
    ex = _validate_bermudan_inputs(
        exercise_times_yrs, swap_maturity_yrs, pay_freq_yrs
    )
    pay = _bermudan_payment_schedule(ex, swap_maturity_yrs, pay_freq_yrs)
    return _lgm_bermudan_benchmark(
        ir_model,
        ex,
        pay,
        fixed_rate_ann,
        notional,
        is_payer,
        n_grid,
        n_quad,
    )


def price_bermudan_swaption(
    model: InterestRateModel | LGMParams,
    exercise_times_yrs: typing.Sequence[float] | np.ndarray,
    swap_maturity_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    is_payer: bool = True,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    n_grid: int = 4001,
    n_quad: int = 80,
) -> PricingResult:
    r"""Price a co-terminal Bermudan swaption under any interest rate model.

    The holder may exercise on any date in ``exercise_times_yrs`` into a
    payer/receiver swap paying at ``pay_freq_yrs`` intervals up to
    ``swap_maturity_yrs``. Pricing is by Longstaff-Schwartz least-squares
    Monte Carlo. For LGM models the result also carries the exact analytical
    benchmark (:func:`benchmark_price_bermudan_swaption`) as
    ``analytical_benchmark_price``.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        exercise_times_yrs: Strictly increasing exercise dates in years.
        swap_maturity_yrs: Final maturity of the underlying swap.
        fixed_rate_ann: Annualised fixed rate of the underlying swap.
        pay_freq_yrs: Fixed-leg payment frequency in years (default: 0.5).
        notional: Notional amount (default: 1.0).
        is_payer: True for a payer swaption, False for a receiver swaption.
        n_paths: Number of Monte Carlo paths (default: 10,000). If None,
            returns the exact analytical price (LGM models only).
        n_steps_per_year: Simulation steps per year (for Monte Carlo).
        seed: Random seed for the Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.
        n_grid: State-grid nodes for the analytical benchmark.
        n_quad: Gauss-Hermite nodes for the analytical benchmark.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error``,
        ``exercise_times_yrs``, ``payment_times_yrs``, ``is_payer`` and (for
        LGM models) ``analytical_benchmark_price``.

    Raises:
        ValueError: If the inputs are invalid (or ``n_paths`` is None for a
            non-LGM model).
    """
    ir_model = _get_ir_model(model)
    ex = _validate_bermudan_inputs(
        exercise_times_yrs, swap_maturity_yrs, pay_freq_yrs
    )
    pay = _bermudan_payment_schedule(ex, swap_maturity_yrs, pay_freq_yrs)
    is_lgm = isinstance(ir_model, LGMModel)

    if n_paths is None:
        if not is_lgm:
            msg = (
                "Analytical Bermudan pricing currently supports LGM models "
                "(or LGMParams); pass n_paths to use Monte Carlo pricing "
                "instead."
            )
            raise ValueError(msg)
        return _lgm_bermudan_benchmark(
            ir_model,
            ex,
            pay,
            fixed_rate_ann,
            notional,
            is_payer,
            n_grid,
            n_quad,
        )

    result = _bermudan_lsm_price(
        ir_model,
        ex,
        pay,
        fixed_rate_ann,
        notional,
        is_payer,
        n_paths,
        n_steps_per_year,
        seed,
        random_type,
        scramble,
    )
    if is_lgm:
        benchmark = _lgm_bermudan_benchmark(
            ir_model,
            ex,
            pay,
            fixed_rate_ann,
            notional,
            is_payer,
            n_grid,
            n_quad,
        )
        result["analytical_benchmark_price"] = float(benchmark["price"])
    return result


# ---------------------------------------------------------------------------
# Public pricing functions: Credit Default Swap (CDS)
# ---------------------------------------------------------------------------


def _get_credit_model(model: CreditModel | CIRHazardRateParams) -> CreditModel:
    """Wrap CIRHazardRateParams in a CIRHazardRateModel if necessary."""
    if isinstance(model, CreditModel):
        return model
    elif isinstance(model, CIRHazardRateParams):
        return CIRHazardRateModel(model)
    else:
        msg = (
            f"model must be a CreditModel or CIRHazardRateParams, "
            f"got {type(model).__name__}"
        )
        raise TypeError(msg)


def benchmark_price_credit_default_swap(
    model: CreditModel | CIRHazardRateParams,
    rate_model: InterestRateModel | LGMParams | None = None,
    recovery_rate: float = 0.4,
    maturity_yrs: float = 5.0,
    coupon_rate_ann: float | None = None,
    pay_freq_yrs: float = 0.25,
    notional: float = 1.0,
    is_buyer: bool = True,
) -> PricingResult:
    r"""Analytical benchmark pricing for a single-name Credit Default Swap (CDS).

    Defaults are monitored on the premium grid :math:`t_1, \dots, t_n`; when a
    default occurs within period :math:`[t_{i-1}, t_i]` the protection leg pays
    :math:`\text{LGD} = 1-R` at :math:`t_i` and no premium is accrued for that
    period. The values today are

    .. math::
        V_{\text{prot}} = \text{LGD}\sum_i
            (Q(t_{i-1}) - Q(t_i))\,P(0,t_i),
        \qquad
        V_{\text{prem}} = K\sum_i Q(t_i)\,\tau\,P(0,t_i).

    When *coupon_rate_ann* is None, the par spread (fair running coupon)
    :math:`K^* = V_{\text{prot}} / \sum_i Q(t_i)\tau P(0,t_i)` is returned.

    Args:
        model: An instantiated :class:`~xvasim.models.base.CreditModel`
            (e.g. :class:`~xvasim.models.credit.CIRHazardRateModel`) or
            :class:`~xvasim.models.credit.CIRHazardRateParams`.
        rate_model: An instantiated
            :class:`~xvasim.models.base.InterestRateModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams` used for discounting.
            If None, discounting is flat at a zero rate.
        recovery_rate: Recovery rate :math:`R` (decimal, default 0.4).
        maturity_yrs: CDS maturity in years.
        coupon_rate_ann: Annualised running (premium) coupon :math:`K`. If None,
            the par spread is computed and the price is 0.
        pay_freq_yrs: Premium payment frequency in years (default 0.25).
        notional: Notional amount (default: 1.0).
        is_buyer: True for buying protection (paying premium).

    Returns:
        :class:`PricingResult` containing ``price``, ``fair_spread_ann``,
        ``protection_leg_pv``, ``premium_leg_pv``, ``survival_probabilities``
        and ``discount_factors``.
    """
    return price_credit_default_swap(
        model=model,
        rate_model=rate_model,
        recovery_rate=recovery_rate,
        maturity_yrs=maturity_yrs,
        coupon_rate_ann=coupon_rate_ann,
        pay_freq_yrs=pay_freq_yrs,
        notional=notional,
        is_buyer=is_buyer,
        n_paths=None,
    )


def price_credit_default_swap(
    model: CreditModel | CIRHazardRateParams,
    rate_model: InterestRateModel | LGMParams | None = None,
    recovery_rate: float = 0.4,
    maturity_yrs: float = 5.0,
    coupon_rate_ann: float | None = None,
    pay_freq_yrs: float = 0.25,
    notional: float = 1.0,
    is_buyer: bool = True,
    n_paths: int | None = 10_000,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price a single-name Credit Default Swap (CDS) on any modular CreditModel.

    The protection buyer pays a running premium :math:`K` on the surviving
    notional and receives :math:`\text{LGD} = 1-R` in case of default. Default
    times are sampled from the model's survival curve
    :math:`Q(t) = P_{\text{surv}}(0,t)`.

    Args:
        model: An instantiated :class:`~xvasim.models.base.CreditModel`
            (e.g. :class:`~xvasim.models.credit.CIRHazardRateModel`) or
            :class:`~xvasim.models.credit.CIRHazardRateParams`.
        rate_model: An instantiated
            :class:`~xvasim.models.base.InterestRateModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams` used for discounting.
            If None, discounting is flat at a zero rate.
        recovery_rate: Recovery rate :math:`R` (decimal, default 0.4).
        maturity_yrs: CDS maturity in years.
        coupon_rate_ann: Annualised running (premium) coupon :math:`K`. If None,
            the par spread is computed and the price is 0.
        pay_freq_yrs: Premium payment frequency in years (default 0.25).
        notional: Notional amount (default: 1.0).
        is_buyer: True for buying protection (paying premium), False for
            selling protection.
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, computes the exact analytical price from the survival
            and discount curves.
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error``,
        ``analytical_benchmark_price``, ``fair_spread_ann``,
        ``protection_leg_pv``, ``premium_leg_pv``, ``survival_probabilities``
        and ``discount_factors``.
    """
    credit_model = _get_credit_model(model)
    ir_model = _get_ir_model(rate_model) if rate_model is not None else None

    if not 0.0 <= recovery_rate < 1.0:
        raise ValueError("recovery_rate must satisfy 0 <= recovery_rate < 1")
    if maturity_yrs <= 0.0:
        raise ValueError("maturity_yrs must be strictly positive.")
    if pay_freq_yrs <= 0.0:
        raise ValueError("pay_freq_yrs must be strictly positive.")
    if coupon_rate_ann is not None and coupon_rate_ann < 0.0:
        raise ValueError("coupon_rate_ann must be non-negative.")

    lgd = 1.0 - recovery_rate
    pay_times = _generate_swap_schedule(maturity_yrs, None, pay_freq_yrs)
    n_periods = len(pay_times)
    tau = float(pay_times[0])

    survival = credit_model.survival_probability(pay_times)
    q_prev = np.concatenate((np.array([1.0]), survival[:-1]))

    if ir_model is not None:
        dfs = np.array(
            [float(ir_model.interpolate_discount_factor(t)) for t in pay_times],
            dtype=np.float64,
        )
    else:
        dfs = np.ones(n_periods, dtype=np.float64)

    protection_leg = lgd * float(np.sum((q_prev - survival) * dfs))
    premium_annuity = float(np.sum(survival * tau * dfs))

    if coupon_rate_ann is None:
        coupon = protection_leg / max(premium_annuity, 1e-18)
        premium_leg = protection_leg
        price_analytical = 0.0
    else:
        coupon = coupon_rate_ann
        premium_leg = coupon * premium_annuity
        net = protection_leg - premium_leg
        price_analytical = net if is_buyer else -net

    base_result: dict[str, typing.Any] = {
        "fair_spread_ann": float(coupon),
        "protection_leg_pv": float(notional * protection_leg),
        "premium_leg_pv": float(notional * premium_leg),
        "survival_probabilities": survival,
        "discount_factors": dfs,
        "payment_times_yrs": pay_times,
        "coupon_rate_ann": float(coupon),
        "analytical_benchmark_price": float(notional * price_analytical),
    }

    if n_paths is None or coupon_rate_ann is None:
        return PricingResult(price=float(notional * price_analytical), **base_result)

    # Monte Carlo default-time sampling from the survival curve
    z_draws = generate_normal_draws(
        n_paths=n_paths,
        dimension=1,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    ).reshape(-1)
    u_draws = np.clip(norm.cdf(z_draws), 1e-15, 1.0 - 1e-15)

    q_asc = survival[::-1]
    count_below = np.sum(q_asc[None, :] < u_draws[:, None], axis=1)
    default_idx = n_periods - count_below

    period_indices = np.arange(n_periods)
    premium_paid = default_idx[:, None] > period_indices[None, :]
    default_here = default_idx[:, None] == period_indices[None, :]

    npv_paths = (
        -coupon * tau * np.sum(premium_paid * dfs[None, :], axis=1)
        + lgd * np.sum(default_here * dfs[None, :], axis=1)
    )
    npv_paths = npv_paths * notional
    if not is_buyer:
        npv_paths = -npv_paths

    price_mc = float(np.mean(npv_paths))
    std_error = float(np.std(npv_paths, ddof=1) / np.sqrt(n_paths))

    return PricingResult(price=price_mc, std_error=std_error, **base_result)

def benchmark_price_cross_currency_swap(
    model: TwoCurrencyFXModel | FXModel,
    domestic_rate_ann: float = 0.0,
    foreign_rate_ann: float = 0.0,
    domestic_spread_ann: float = 0.0,
    foreign_spread_ann: float = 0.0,
    domestic_leg_type: SwapLegType | str = SwapLegType.FIXED,
    foreign_leg_type: SwapLegType | str = SwapLegType.FLOATING,
    tenor_yrs: float | None = None,
    payment_times_yrs: np.ndarray | list[float] | None = None,
    pay_freq_yrs: float = 0.5,
    foreign_notional: float = 1.0,
    domestic_notional: float | None = None,
    is_domestic_payer: bool = True,
    exchange_notionals: bool = True,
) -> PricingResult:
    r"""Exact analytical closed-form benchmark pricing for Cross-Currency Swaps.

    Evaluates the exact present value and fair rates/spreads from the underlying
    domestic and foreign discount curves across any supported leg structure:
    Fixed-for-Floating, Fixed-for-Fixed, or Floating-for-Floating (basis swap).

    Args:
        model: A :class:`~xvasim.models.fx.TwoCurrencyFXModel` or a modular
            :class:`~xvasim.models.base.FXModel` with domestic and foreign
            interest rate models.
        domestic_rate_ann: Annualised fixed coupon on domestic leg (if fixed).
        foreign_rate_ann: Annualised fixed coupon on foreign leg (if fixed).
        domestic_spread_ann: Annualised spread on domestic floating rate (if floating).
        foreign_spread_ann: Annualised spread on foreign floating rate (if floating).
        domestic_leg_type: Leg type for domestic currency (:class:`SwapLegType`
            or ``"fixed"`` / ``"floating"``).
        foreign_leg_type: Leg type for foreign currency (:class:`SwapLegType`
            or ``"fixed"`` / ``"floating"``).
        tenor_yrs: Total swap tenor in years (used if *payment_times_yrs* is None).
        payment_times_yrs: Custom array or list of payment dates in years.
        pay_freq_yrs: Payment frequency in years (default: 0.5 = semi-annual).
        foreign_notional: Foreign currency notional amount (default: 1.0).
        domestic_notional: Domestic currency notional amount. If None, defaults
            to ``foreign_notional * spot_fx`` (at-the-money notional matching).
        is_domestic_payer: True if paying domestic leg and receiving foreign leg;
            False if receiving domestic leg and paying foreign leg.
        exchange_notionals: If True, includes principal notional exchanges at
            inception (:math:`t=0`) and maturity (:math:`t=T`).

    Returns:
        :class:`PricingResult` with analytical benchmark results.
    """
    return price_cross_currency_swap(
        model=model,
        domestic_rate_ann=domestic_rate_ann,
        foreign_rate_ann=foreign_rate_ann,
        domestic_spread_ann=domestic_spread_ann,
        foreign_spread_ann=foreign_spread_ann,
        domestic_leg_type=domestic_leg_type,
        foreign_leg_type=foreign_leg_type,
        tenor_yrs=tenor_yrs,
        payment_times_yrs=payment_times_yrs,
        pay_freq_yrs=pay_freq_yrs,
        foreign_notional=foreign_notional,
        domestic_notional=domestic_notional,
        is_domestic_payer=is_domestic_payer,
        exchange_notionals=exchange_notionals,
        n_paths=None,
    )

def price_cross_currency_swap(
    model: TwoCurrencyFXModel | FXModel,
    domestic_rate_ann: float = 0.0,
    foreign_rate_ann: float = 0.0,
    domestic_spread_ann: float = 0.0,
    foreign_spread_ann: float = 0.0,
    domestic_leg_type: SwapLegType | str = SwapLegType.FIXED,
    foreign_leg_type: SwapLegType | str = SwapLegType.FLOATING,
    tenor_yrs: float | None = None,
    payment_times_yrs: np.ndarray | list[float] | None = None,
    pay_freq_yrs: float = 0.5,
    foreign_notional: float = 1.0,
    domestic_notional: float | None = None,
    is_domestic_payer: bool = True,
    exchange_notionals: bool = True,
    n_paths: int | None = 10_000,
    n_steps: int = 100,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
) -> PricingResult:
    r"""Price a Cross-Currency Swap (XCCY) supporting multi-currency rate dynamics.

    A cross-currency swap exchanges interest cash flows and principal notionals
    between two different currencies: **Domestic** (numeraire currency) and
    **Foreign**. Supported leg types on either side include:
    - **Fixed vs. Floating** (e.g. Fixed domestic coupon vs Floating foreign rate)
    - **Fixed vs. Fixed** (Fixed domestic coupon vs Fixed foreign coupon)
    - **Floating vs. Floating** (Cross-currency basis swap)

    Args:
        model: A :class:`~xvasim.models.fx.TwoCurrencyFXModel` or a modular
            :class:`~xvasim.models.base.FXModel` with domestic and foreign
            interest rate models.
        domestic_rate_ann: Annualised fixed coupon on domestic leg (if fixed).
        foreign_rate_ann: Annualised fixed coupon on foreign leg (if fixed).
        domestic_spread_ann: Annualised spread on domestic floating rate (if floating).
        foreign_spread_ann: Annualised spread on foreign floating rate (if floating).
        domestic_leg_type: Leg type for domestic currency (:class:`SwapLegType`
            or ``"fixed"`` / ``"floating"``).
        foreign_leg_type: Leg type for foreign currency (:class:`SwapLegType`
            or ``"fixed"`` / ``"floating"``).
        tenor_yrs: Total swap tenor in years (used if *payment_times_yrs* is None).
        payment_times_yrs: Custom array or list of payment dates in years.
        pay_freq_yrs: Payment frequency in years (default: 0.5 = semi-annual).
        foreign_notional: Foreign currency notional amount (default: 1.0).
        domestic_notional: Domestic currency notional amount. If None, defaults
            to ``foreign_notional * spot_fx`` (at-the-money notional matching).
        is_domestic_payer: True if paying domestic leg and receiving foreign leg;
            False if receiving domestic leg and paying foreign leg.
        exchange_notionals: If True, includes principal notional exchanges at
            inception (:math:`t=0`) and maturity (:math:`t=T`).
        n_paths: Number of Monte Carlo simulation paths (default: 10,000).
            If None, computes the exact analytical closed-form price.
        n_steps: Number of simulation steps (for Monte Carlo).
        seed: Random seed for Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.

    Returns:
        :class:`PricingResult` containing:

        - ``"price"`` — Net present value in domestic currency.
        - ``"domestic_leg_pv"`` — PV of domestic leg in domestic currency.
        - ``"foreign_leg_pv_domestic"`` — PV of foreign leg (domestic currency).
        - ``"foreign_leg_pv_foreign"`` — PV of foreign leg (foreign currency).
        - ``"notional_exchange_pv"`` — PV of notional exchanges (domestic currency).
        - ``"fair_foreign_rate"`` — Fair fixed foreign rate.
        - ``"fair_foreign_spread"`` — Fair foreign basis spread.
        - ``"fair_domestic_rate"`` — Fair fixed domestic rate.
        - ``"fair_domestic_spread"`` — Fair domestic spread.
        - ``"annuity_domestic"`` — Domestic forward annuity / PV01.
        - ``"annuity_foreign"`` — Foreign forward annuity / PV01.
        - ``"std_error"`` — Monte Carlo standard error (if ``n_paths`` is provided).
        - ``"analytical_benchmark_price"`` — Exact analytical benchmark price.
    """
    if isinstance(model, TwoCurrencyFXModel):
        fx_model = model
    elif (
        isinstance(model, FXModel)
        and hasattr(model, "domestic_ir_model")
        and hasattr(model, "foreign_ir_model")
    ):
        fx_model = typing.cast(TwoCurrencyFXModel, model)
    else:
        msg = (
            f"model must be TwoCurrencyFXModel or FXModel "
            f"with domestic/foreign IR models, got {type(model).__name__}"
        )
        raise TypeError(msg)

    dom_ir = fx_model.domestic_ir_model
    for_ir = fx_model.foreign_ir_model
    spot_fx = fx_model.spot_fx

    dom_type = _parse_swap_leg_type(domestic_leg_type, "domestic_leg_type")
    for_type = _parse_swap_leg_type(foreign_leg_type, "foreign_leg_type")

    for_notional = foreign_notional
    dom_notional = (
        domestic_notional
        if domestic_notional is not None
        else for_notional * spot_fx
    )

    pay_times = _generate_swap_schedule(tenor_yrs, payment_times_yrs, pay_freq_yrs)
    n_periods = len(pay_times)

    t_starts = np.insert(pay_times[:-1], 0, 0.0)
    t_ends = pay_times
    tau_vec = t_ends - t_starts

    df_d_ends = np.array(
        [float(dom_ir.interpolate_discount_factor(t)) for t in t_ends],
        dtype=np.float64,
    )
    df_d_starts = np.array(
        [float(dom_ir.interpolate_discount_factor(t)) for t in t_starts],
        dtype=np.float64,
    )
    df_f_ends = np.array(
        [float(for_ir.interpolate_discount_factor(t)) for t in t_ends],
        dtype=np.float64,
    )
    df_f_starts = np.array(
        [float(for_ir.interpolate_discount_factor(t)) for t in t_starts],
        dtype=np.float64,
    )

    annuity_dom = float(np.sum(tau_vec * df_d_ends))
    annuity_for = float(np.sum(tau_vec * df_f_ends))

    # Domestic leg PV
    if dom_type is SwapLegType.FIXED:
        dom_leg_pv = dom_notional * domestic_rate_ann * annuity_dom
    else:
        dom_leg_pv = dom_notional * (
            (df_d_starts[0] - df_d_ends[-1]) + domestic_spread_ann * annuity_dom
        )

    # Foreign leg PV (in foreign currency)
    if for_type is SwapLegType.FIXED:
        for_leg_pv_foreign = for_notional * foreign_rate_ann * annuity_for
    else:
        for_leg_pv_foreign = for_notional * (
            (df_f_starts[0] - df_f_ends[-1]) + foreign_spread_ann * annuity_for
        )

    for_leg_pv_domestic = spot_fx * for_leg_pv_foreign

    # Notional exchanges PV (in domestic currency)
    if exchange_notionals:
        init_exchange_pv = -dom_notional + spot_fx * for_notional
        final_exchange_pv = (
            dom_notional * df_d_ends[-1] - spot_fx * for_notional * df_f_ends[-1]
        )
        notional_exchange_pv = init_exchange_pv + final_exchange_pv
    else:
        notional_exchange_pv = 0.0

    # Net swap price (analytical)
    if is_domestic_payer:
        price_analytical = for_leg_pv_domestic - dom_leg_pv + notional_exchange_pv
    else:
        price_analytical = dom_leg_pv - for_leg_pv_domestic - notional_exchange_pv

    # Fair rate / spread solving (analytical)
    target_for_pv_dom = dom_leg_pv - notional_exchange_pv
    target_for_pv_for = target_for_pv_dom / max(spot_fx, 1e-18)

    if for_type is SwapLegType.FIXED:
        fair_foreign_rate = float(
            target_for_pv_for / (for_notional * max(annuity_for, 1e-18))
        )
        fair_foreign_spread = 0.0
    else:
        fair_foreign_rate = 0.0
        fair_foreign_spread = float(
            (target_for_pv_for / for_notional - (df_f_starts[0] - df_f_ends[-1]))
            / max(annuity_for, 1e-18)
        )

    target_dom_pv = for_leg_pv_domestic + notional_exchange_pv
    if dom_type is SwapLegType.FIXED:
        fair_domestic_rate = float(
            target_dom_pv / (dom_notional * max(annuity_dom, 1e-18))
        )
        fair_domestic_spread = 0.0
    else:
        fair_domestic_rate = 0.0
        fair_domestic_spread = float(
            (target_dom_pv / dom_notional - (df_d_starts[0] - df_d_ends[-1]))
            / max(annuity_dom, 1e-18)
        )

    base_result: dict[str, typing.Any] = {
        "price": price_analytical,
        "domestic_leg_pv": dom_leg_pv,
        "foreign_leg_pv_domestic": for_leg_pv_domestic,
        "foreign_leg_pv_foreign": for_leg_pv_foreign,
        "notional_exchange_pv": notional_exchange_pv,
        "fair_foreign_rate": fair_foreign_rate,
        "fair_foreign_spread": fair_foreign_spread,
        "fair_domestic_rate": fair_domestic_rate,
        "fair_domestic_spread": fair_domestic_spread,
        "annuity_domestic": annuity_dom,
        "annuity_foreign": annuity_for,
    }

    if n_paths is None:
        return PricingResult(base_result)

    # Monte Carlo simulation
    maturity_yrs = float(t_ends[-1])
    n_steps_actual = max(n_steps, n_periods * 5)

    sim_times, x_dom, x_for, fx_spot = fx_model.simulate_paths(
        maturity_yrs=maturity_yrs,
        n_paths=n_paths,
        n_steps=n_steps_actual,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )

    df_d_paths = dom_ir.discount_path(sim_times, x_dom)

    idx_starts = [int(np.argmin(np.abs(sim_times - t))) for t in t_starts]
    idx_ends = [int(np.argmin(np.abs(sim_times - t))) for t in t_ends]

    pv_d_paths = np.zeros(n_paths, dtype=np.float64)
    pv_f_dom_paths = np.zeros(n_paths, dtype=np.float64)
    pv_f_for_paths = np.zeros(n_paths, dtype=np.float64)

    for i in range(n_periods):
        tau = float(tau_vec[i])
        idx_s = idx_starts[i]
        idx_e = idx_ends[i]
        t_s = float(t_starts[i])
        t_e = float(t_ends[i])

        # Domestic coupon
        if dom_type is SwapLegType.FIXED:
            cf_d = np.full(
                n_paths, dom_notional * domestic_rate_ann * tau, dtype=np.float64
            )
        else:
            if t_s == 0.0:
                df_d_0_e = float(dom_ir.interpolate_discount_factor(t_e))
                l_d = np.full(n_paths, (1.0 / df_d_0_e - 1.0) / tau, dtype=np.float64)
            else:
                p_d_mat = dom_ir.zero_coupon_bond(t_s, t_e, x_dom[:, idx_s])
                l_d = (1.0 / np.maximum(p_d_mat, 1e-18) - 1.0) / tau
            cf_d = dom_notional * (l_d + domestic_spread_ann) * tau

        # Foreign coupon
        if for_type is SwapLegType.FIXED:
            cf_f = np.full(
                n_paths, foreign_notional * foreign_rate_ann * tau, dtype=np.float64
            )
        else:
            if t_s == 0.0:
                df_f_0_e = float(for_ir.interpolate_discount_factor(t_e))
                l_f = np.full(n_paths, (1.0 / df_f_0_e - 1.0) / tau, dtype=np.float64)
            else:
                p_f_mat = for_ir.zero_coupon_bond(t_s, t_e, x_for[:, idx_s])
                l_f = (1.0 / np.maximum(p_f_mat, 1e-18) - 1.0) / tau
            cf_f = foreign_notional * (l_f + foreign_spread_ann) * tau

        cf_f_dom = cf_f * fx_spot[:, idx_e]
        df_d_pay = df_d_paths[:, idx_e]

        pv_d_paths += cf_d * df_d_pay
        pv_f_dom_paths += cf_f_dom * df_d_pay
        pv_f_for_paths += cf_f * float(df_f_ends[i])

    if exchange_notionals:
        idx_mat = idx_ends[-1]
        init_notional_dom = -dom_notional + spot_fx * for_notional
        final_notional_dom_paths = (
            dom_notional - fx_spot[:, idx_mat] * for_notional
        ) * df_d_paths[:, idx_mat]
        notional_pv_paths = init_notional_dom + final_notional_dom_paths
    else:
        notional_pv_paths = np.zeros(n_paths, dtype=np.float64)

    if is_domestic_payer:
        total_pv_mc = (pv_f_dom_paths - pv_d_paths) + notional_pv_paths
    else:
        total_pv_mc = (pv_d_paths - pv_f_dom_paths) - notional_pv_paths

    price_mc = float(np.mean(total_pv_mc))
    std_error = float(np.std(total_pv_mc) / np.sqrt(n_paths))

    base_result["price"] = price_mc
    base_result["std_error"] = std_error
    base_result["domestic_leg_pv"] = float(np.mean(pv_d_paths))
    base_result["foreign_leg_pv_domestic"] = float(np.mean(pv_f_dom_paths))
    base_result["foreign_leg_pv_foreign"] = float(np.mean(pv_f_for_paths))
    base_result["notional_exchange_pv"] = float(np.mean(notional_pv_paths))
    base_result["analytical_benchmark_price"] = price_analytical

    return PricingResult(base_result)
