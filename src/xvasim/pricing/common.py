"""Shared enums, result containers, and internal helpers for ``xvasim.pricing``."""

from __future__ import annotations

import enum
import typing

import numpy as np

from ..models.base import (
    CreditModel,
    FXModel,
    InterestRateModel,
)
from ..models.credit.cir import CIRHazardRateModel, CIRHazardRateParams
from ..models.fx.garman_kohlhagen import (
    GarmanKohlhagenFXModel,
    GarmanKohlhagenFXParams,
)
from ..models.fx.heston import HestonFXModel, HestonFXParams
from ..models.ir.lgm import LGMModel, LGMParams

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
# Internal Model & Input Resolution Helpers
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


# ---------------------------------------------------------------------------
# LGM & Curve Helpers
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
