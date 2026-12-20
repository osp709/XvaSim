"""Automatic-differentiation Greeks for FX, interest-rate, and inflation trades.

This module provides a dependency-free forward-mode automatic-differentiation
(AD) engine built on dual numbers (:class:`Dual` for first-order sensitivities
and :class:`Dual2` for full second-order Hessian / cross-gamma matrices)
together with :func:`compute_greeks`, which differentiates analytical
closed-form / quadrature pricers or pathwise Monte Carlo payoffs evaluated on
frozen quasi-random draws.

Supported trade descriptors
---------------------------
- **FX** (:mod:`xvasim.portfolio`): :class:`FXForwardTrade`,
  :class:`FXEuropeanOptionTrade`
- **Interest Rates**: :class:`ForwardRateAgreementTrade`,
  :class:`InterestRateSwapTrade`, :class:`SwaptionTrade`
- **Inflation (CPI)**: :class:`ZeroCouponInflationSwapTrade`,
  :class:`YearOnYearInflationSwapTrade`, :class:`CPIOptionTrade`

Sensitivities follow the library units and naming conventions (``_yrs`` for
tenors/maturities, ``_ann`` for annualised rates/vols). Every order-2 AD call
populates ``sensitivities`` (first-order gradient map) and ``hessian`` (the full
symmetric second-order derivative matrix including cross-gammas).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import typing

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import erf

from .models.base import FXModel, InflationModel, InterestRateModel
from .models.fx.garman_kohlhagen import GarmanKohlhagenFXModel
from .models.inflation.black_inflation import BlackInflationModel
from .models.inflation.jarrow_yildirim import JarrowYildirimModel
from .models.ir.cir import CIRInterestRateModel
from .models.ir.hull_white import HullWhite1FModel
from .models.ir.lgm import LGMModel, LGMParams
from .models.ir.vasicek import VasicekModel
from .portfolio import FXEuropeanOptionTrade, FXForwardTrade, _option_is_call
from .pricing_engine import (
    OptionType,
    _b_function_kernel,
    _first_sign_change,
    _generate_swap_schedule,
    _get_ir_model,
    _integrated_real_rate_variance,
    _ir_b_kernel_profile,
)
from .qmc import RandomSequenceType, generate_normal_draws

if typing.TYPE_CHECKING:
    from typing import Any

__all__ = [
    "CPIOptionTrade",
    "Dual",
    "Dual2",
    "ForwardRateAgreementTrade",
    "GreeksResult",
    "InterestRateSwapTrade",
    "SwaptionTrade",
    "YearOnYearInflationSwapTrade",
    "ZeroCouponInflationSwapTrade",
    "compute_greeks",
]

type TradeInput = (
    FXForwardTrade
    | FXEuropeanOptionTrade
    | ForwardRateAgreementTrade
    | InterestRateSwapTrade
    | SwaptionTrade
    | ZeroCouponInflationSwapTrade
    | YearOnYearInflationSwapTrade
    | CPIOptionTrade
)
type ModelInput = FXModel | InterestRateModel | LGMParams | InflationModel


# ---------------------------------------------------------------------------
# Trade contracts for IR and inflation Greeks
# ---------------------------------------------------------------------------


def _validate_trade_header(trade_id: str, notional: float) -> None:
    """Validate common trade identifier and notional fields."""
    if not trade_id or not isinstance(trade_id, str):
        msg = f"trade_id must be a non-empty string, got {trade_id!r}"
        raise ValueError(msg)
    if not np.isfinite(notional):
        msg = f"notional must be finite, got {notional}"
        raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class ForwardRateAgreementTrade:
    """Single-period Forward Rate Agreement (FRA) contract descriptor.

    Attributes:
        trade_id: Unique trade identifier.
        notional: Contract notional amount.
        fixed_rate_ann: Contracted annualised fixed rate ``K``.
        start_yrs: Fixing / period start time ``T_1`` in years.
        end_yrs: Settlement / period end time ``T_2`` in years.
        is_payer: If True, pays fixed and receives floating.
    """

    trade_id: str
    notional: float
    fixed_rate_ann: float
    start_yrs: float
    end_yrs: float
    is_payer: bool = True

    def __post_init__(self) -> None:
        _validate_trade_header(self.trade_id, self.notional)
        if not np.isfinite(self.fixed_rate_ann):
            msg = f"fixed_rate_ann must be finite, got {self.fixed_rate_ann}"
            raise ValueError(msg)
        if self.start_yrs < 0.0:
            msg = f"start_yrs must be non-negative, got {self.start_yrs}"
            raise ValueError(msg)
        if self.end_yrs <= self.start_yrs:
            msg = (
                f"end_yrs ({self.end_yrs}) must exceed start_yrs ({self.start_yrs})"
            )
            raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class InterestRateSwapTrade:
    """Single-currency vanilla Interest Rate Swap (IRS) contract descriptor.

    Attributes:
        trade_id: Unique trade identifier.
        notional: Swap notional amount.
        fixed_rate_ann: Annualised fixed coupon rate ``K``.
        tenor_yrs: Total swap tenor in years (used if ``payment_times_yrs`` is None).
        payment_times_yrs: Optional explicit coupon payment dates in years.
        pay_freq_yrs: Coupon frequency in years when ``tenor_yrs`` is given.
        spread_ann: Annualised spread on the floating leg.
        is_payer: If True, pays fixed and receives floating.
    """

    trade_id: str
    notional: float
    fixed_rate_ann: float
    tenor_yrs: float | None = None
    payment_times_yrs: tuple[float, ...] | list[float] | np.ndarray | None = None
    pay_freq_yrs: float = 0.5
    spread_ann: float = 0.0
    is_payer: bool = True

    def __post_init__(self) -> None:
        _validate_trade_header(self.trade_id, self.notional)
        if not np.isfinite(self.fixed_rate_ann) or not np.isfinite(self.spread_ann):
            msg = "fixed_rate_ann and spread_ann must be finite"
            raise ValueError(msg)
        pts = (
            list(self.payment_times_yrs)
            if isinstance(self.payment_times_yrs, tuple)
            else self.payment_times_yrs
        )
        _generate_swap_schedule(self.tenor_yrs, pts, self.pay_freq_yrs)


@dataclasses.dataclass(frozen=True)
class SwaptionTrade:
    """European cash-settled payer/receiver swaption contract descriptor.

    Attributes:
        trade_id: Unique trade identifier.
        notional: Underlying swap notional.
        expiry_yrs: Option expiry ``T_0`` in years.
        swap_tenor_yrs: Underlying swap tenor ``T_n - T_0`` in years.
        fixed_rate_ann: Annualised strike coupon rate ``K``.
        pay_freq_yrs: Underlying fixed-leg payment frequency in years.
        is_payer: If True, payer swaption; if False, receiver swaption.
    """

    trade_id: str
    notional: float
    expiry_yrs: float
    swap_tenor_yrs: float
    fixed_rate_ann: float
    pay_freq_yrs: float = 0.5
    is_payer: bool = True

    def __post_init__(self) -> None:
        _validate_trade_header(self.trade_id, self.notional)
        if self.expiry_yrs < 0.0:
            msg = f"expiry_yrs must be non-negative, got {self.expiry_yrs}"
            raise ValueError(msg)
        if self.swap_tenor_yrs <= 0.0:
            msg = f"swap_tenor_yrs must be positive, got {self.swap_tenor_yrs}"
            raise ValueError(msg)
        if self.pay_freq_yrs <= 0.0:
            msg = f"pay_freq_yrs must be positive, got {self.pay_freq_yrs}"
            raise ValueError(msg)
        if not np.isfinite(self.fixed_rate_ann):
            msg = f"fixed_rate_ann must be finite, got {self.fixed_rate_ann}"
            raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class ZeroCouponInflationSwapTrade:
    """Zero-Coupon Inflation Swap (ZCIS) contract descriptor.

    Attributes:
        trade_id: Unique trade identifier.
        notional: Trade notional amount.
        strike_rate_ann: Annualised fixed inflation rate ``K``.
        maturity_yrs: Swap maturity in years.
        is_payer: If True, pays fixed and receives realized CPI return.
    """

    trade_id: str
    notional: float
    strike_rate_ann: float
    maturity_yrs: float
    is_payer: bool = True

    def __post_init__(self) -> None:
        _validate_trade_header(self.trade_id, self.notional)
        if not np.isfinite(self.strike_rate_ann) or self.strike_rate_ann <= -1.0:
            msg = f"strike_rate_ann must exceed -1.0, got {self.strike_rate_ann}"
            raise ValueError(msg)
        if self.maturity_yrs <= 0.0:
            msg = f"maturity_yrs must be strictly positive, got {self.maturity_yrs}"
            raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class YearOnYearInflationSwapTrade:
    """Year-on-Year (YoY) Inflation Swap contract descriptor.

    Attributes:
        trade_id: Unique trade identifier.
        notional: Trade notional amount.
        fixed_rate_ann: Annualised fixed swap coupon rate ``K``.
        payment_times_yrs: Payment dates in years (strictly positive).
        is_payer: If True, pays fixed and receives annual CPI growth.
    """

    trade_id: str
    notional: float
    fixed_rate_ann: float
    payment_times_yrs: tuple[float, ...] | list[float] | np.ndarray
    is_payer: bool = True

    def __post_init__(self) -> None:
        _validate_trade_header(self.trade_id, self.notional)
        if not np.isfinite(self.fixed_rate_ann):
            msg = f"fixed_rate_ann must be finite, got {self.fixed_rate_ann}"
            raise ValueError(msg)
        pay_times = np.sort(np.asarray(self.payment_times_yrs, dtype=np.float64))
        if len(pay_times) == 0 or float(pay_times[0]) <= 0.0:
            msg = "payment_times_yrs must be non-empty with strictly positive entries"
            raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class CPIOptionTrade:
    """European Zero-Coupon CPI Option (Caplet / Floorlet) contract descriptor.

    Attributes:
        trade_id: Unique trade identifier.
        notional: Trade notional amount.
        strike_rate_ann: Annualised inflation strike rate ``K``.
        maturity_yrs: Option expiry in years.
        option_type: ``OptionType.CALL`` / ``"call"`` or ``"put"``.
    """

    trade_id: str
    notional: float
    strike_rate_ann: float
    maturity_yrs: float
    option_type: OptionType | str = OptionType.CALL

    def __post_init__(self) -> None:
        _validate_trade_header(self.trade_id, self.notional)
        if not np.isfinite(self.strike_rate_ann) or self.strike_rate_ann <= -1.0:
            msg = f"strike_rate_ann must exceed -1.0, got {self.strike_rate_ann}"
            raise ValueError(msg)
        if self.maturity_yrs <= 0.0:
            msg = f"maturity_yrs must be strictly positive, got {self.maturity_yrs}"
            raise ValueError(msg)
        _option_is_call(self.option_type)


# ---------------------------------------------------------------------------
# Forward-mode automatic differentiation engine (dual numbers)
# ---------------------------------------------------------------------------


def _bx(v: np.ndarray) -> np.ndarray:
    """Expand a dual value so it broadcasts against the trailing seed axis."""
    return v if v.ndim == 0 else v[..., np.newaxis]


def _bxh(v: np.ndarray, is_full: bool) -> np.ndarray:
    """Expand a dual value to broadcast against 1 or 2 trailing Hessian axes."""
    if not is_full:
        return _bx(v)
    return v if v.ndim == 0 else v[..., np.newaxis, np.newaxis]


def _gg(g1: np.ndarray, g2: np.ndarray, is_full: bool) -> np.ndarray:
    """Compute diagonal product or full outer product of gradient vectors."""
    if not is_full:
        return g1 * g2
    return g1[..., :, np.newaxis] * g2[..., np.newaxis, :]


class Dual:
    """First-order forward-mode dual number: value plus gradient vector.

    Attributes:
        v: Primal value (0-d or 1-d array).
        g: Gradient vector; shape ``v.shape + (n_seeds,)``.
    """

    __slots__ = ("g", "v")
    __array_priority__: typing.ClassVar[int] = 1000

    def __init__(self, v: np.ndarray | float, g: np.ndarray | float) -> None:
        self.v = np.asarray(v, dtype=np.float64)
        self.g = np.asarray(g, dtype=np.float64)

    def __add__(self, other: Any) -> Dual:
        return typing.cast(Dual, _add(self, other))

    def __radd__(self, other: Any) -> Dual:
        return typing.cast(Dual, _add(other, self))

    def __sub__(self, other: Any) -> Dual:
        return typing.cast(Dual, _add(self, _neg(other)))

    def __rsub__(self, other: Any) -> Dual:
        return typing.cast(Dual, _add(other, _neg(self)))

    def __mul__(self, other: Any) -> Dual:
        return typing.cast(Dual, _mul(self, other))

    def __rmul__(self, other: Any) -> Dual:
        return typing.cast(Dual, _mul(other, self))

    def __truediv__(self, other: Any) -> Dual:
        return typing.cast(Dual, _div(self, other))

    def __rtruediv__(self, other: Any) -> Dual:
        return typing.cast(Dual, _div(other, self))

    def __pow__(self, other: Any) -> Dual:
        return typing.cast(Dual, _pow(self, other))

    def __neg__(self) -> Dual:
        return typing.cast(Dual, _mul(self, -1.0))


class Dual2:
    """Second-order forward-mode dual number for diagonal or full Hessian AD.

    Attributes:
        v: Primal value (0-d or 1-d array).
        g: First derivative vector; shape ``v.shape + (n_seeds,)``.
        h: Second derivatives; shape ``v.shape + (n_seeds,)`` for diagonal mode
            or ``v.shape + (n_seeds, n_seeds)`` for full Hessian mode.
    """

    __slots__ = ("g", "h", "v")
    __array_priority__: typing.ClassVar[int] = 1001

    def __init__(
        self,
        v: np.ndarray | float,
        g: np.ndarray | float,
        h: np.ndarray | float,
    ) -> None:
        self.v = np.asarray(v, dtype=np.float64)
        self.g = np.asarray(g, dtype=np.float64)
        self.h = np.asarray(h, dtype=np.float64)

    @property
    def is_full_hessian(self) -> bool:
        """Whether ``h`` stores the full ``(n_seeds, n_seeds)`` Hessian matrix."""
        return self.h.ndim == self.g.ndim + 1

    def __add__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _add(self, other))

    def __radd__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _add(other, self))

    def __sub__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _add(self, _neg(other)))

    def __rsub__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _add(other, _neg(self)))

    def __mul__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _mul(self, other))

    def __rmul__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _mul(other, self))

    def __truediv__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _div(self, other))

    def __rtruediv__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _div(other, self))

    def __pow__(self, other: Any) -> Dual2:
        return typing.cast(Dual2, _pow(self, other))

    def __neg__(self) -> Dual2:
        return typing.cast(Dual2, _mul(self, -1.0))


def _to_d1(x: Any) -> Dual | np.ndarray:
    return x if isinstance(x, Dual) else np.asarray(x, dtype=np.float64)


def _to_d2(x: Any, *, full_hessian: bool = False) -> Dual2 | np.ndarray:
    if isinstance(x, Dual2):
        if full_hessian and not x.is_full_hessian:
            n_seeds = x.g.shape[-1]
            h_full = np.zeros((*x.g.shape, n_seeds), dtype=np.float64)
            idx = np.arange(n_seeds)
            h_full[..., idx, idx] = x.h
            return Dual2(x.v, x.g, h_full)
        return x
    if isinstance(x, Dual):
        h_shape = (*x.g.shape, x.g.shape[-1]) if full_hessian else x.g.shape
        return Dual2(x.v, x.g, np.zeros(h_shape, dtype=np.float64))
    return np.asarray(x, dtype=np.float64)


def _needs_full_hessian(a: Any, b: Any) -> bool:
    return (isinstance(a, Dual2) and a.is_full_hessian) or (
        isinstance(b, Dual2) and b.is_full_hessian
    )


def _add(a: Any, b: Any) -> Dual | Dual2 | np.ndarray:
    if isinstance(a, Dual2) or isinstance(b, Dual2):
        full = _needs_full_hessian(a, b)
        return _add2(
            _to_d2(a, full_hessian=full), _to_d2(b, full_hessian=full)
        )
    if isinstance(a, Dual) or isinstance(b, Dual):
        return _add1(_to_d1(a), _to_d1(b))
    return np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)


def _add1(a: Dual | np.ndarray, b: Dual | np.ndarray) -> Dual | np.ndarray:
    a_d = isinstance(a, Dual)
    b_d = isinstance(b, Dual)
    g: np.ndarray
    if a_d and b_d:
        g = a.g + b.g
    elif a_d:
        assert isinstance(a, Dual)
        g = np.broadcast_to(a.g, (*(a.v + np.asarray(b)).shape, a.g.shape[-1]))
    else:
        b_dual = typing.cast(Dual, b)
        g = np.broadcast_to(
            b_dual.g, (*(np.asarray(a) + b_dual.v).shape, b_dual.g.shape[-1])
        )
    v = (a.v if a_d else np.asarray(a)) + (b.v if b_d else np.asarray(b))
    return Dual(np.asarray(v, dtype=np.float64), np.asarray(g, dtype=np.float64))


def _add2(a: Dual2 | np.ndarray, b: Dual2 | np.ndarray) -> Dual2 | np.ndarray:
    a_d = isinstance(a, Dual2)
    b_d = isinstance(b, Dual2)
    if a_d and b_d:
        return Dual2(a.v + b.v, a.g + b.g, a.h + b.h)
    if a_d:
        assert isinstance(a, Dual2)
        bv = np.asarray(b)
        v = a.v + bv
        g = np.broadcast_to(a.g, v.shape + a.g.shape[a.v.ndim :])
        h = np.broadcast_to(a.h, v.shape + a.h.shape[a.v.ndim :])
        return Dual2(v, g, h)
    av = np.asarray(a)
    b_d2 = typing.cast(Dual2, b)
    v = av + b_d2.v
    g = np.broadcast_to(b_d2.g, v.shape + b_d2.g.shape[b_d2.v.ndim :])
    h = np.broadcast_to(b_d2.h, v.shape + b_d2.h.shape[b_d2.v.ndim :])
    return Dual2(v, g, h)


def _mul(a: Any, b: Any) -> Dual | Dual2 | np.ndarray:
    if isinstance(a, Dual2) or isinstance(b, Dual2):
        full = _needs_full_hessian(a, b)
        return _mul2(
            _to_d2(a, full_hessian=full),
            _to_d2(b, full_hessian=full),
            full_hessian=full,
        )
    if isinstance(a, Dual) or isinstance(b, Dual):
        return _mul1(_to_d1(a), _to_d1(b))
    return np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64)


def _mul1(a: Dual | np.ndarray, b: Dual | np.ndarray) -> Dual | np.ndarray:
    a_d = isinstance(a, Dual)
    b_d = isinstance(b, Dual)
    if a_d and b_d:
        v = a.v * b.v
        g = a.g * _bx(b.v) + b.g * _bx(a.v)
    elif a_d:
        assert isinstance(a, Dual)
        bv = np.asarray(b)
        v = a.v * bv
        g = a.g * _bx(bv)
    else:
        av = np.asarray(a)
        v = av * typing.cast(Dual, b).v
        g = _bx(av) * typing.cast(Dual, b).g
    return Dual(np.asarray(v, dtype=np.float64), np.asarray(g, dtype=np.float64))


def _mul2(
    a: Dual2 | np.ndarray,
    b: Dual2 | np.ndarray,
    *,
    full_hessian: bool,
) -> Dual2 | np.ndarray:
    a_d = isinstance(a, Dual2)
    b_d = isinstance(b, Dual2)
    if a_d and b_d:
        v = a.v * b.v
        g = a.g * _bx(b.v) + b.g * _bx(a.v)
        h = (
            a.h * _bxh(b.v, full_hessian)
            + _gg(a.g, b.g, full_hessian)
            + _gg(b.g, a.g, full_hessian)
            + b.h * _bxh(a.v, full_hessian)
        )
    elif a_d:
        assert isinstance(a, Dual2)
        bv = np.asarray(b)
        v = a.v * bv
        g = a.g * _bx(bv)
        h = a.h * _bxh(bv, full_hessian)
    else:
        av = np.asarray(a)
        b_d2 = typing.cast(Dual2, b)
        v = av * b_d2.v
        g = _bx(av) * b_d2.g
        h = _bxh(av, full_hessian) * b_d2.h
    return Dual2(
        np.asarray(v, dtype=np.float64),
        np.asarray(g, dtype=np.float64),
        np.asarray(h, dtype=np.float64),
    )


def _neg(a: Any) -> Dual | Dual2 | np.ndarray:
    return _mul(a, -1.0)


def _sub(a: Any, b: Any) -> Dual | Dual2 | np.ndarray:
    return _add(a, _neg(b))


def _unary_d1(x: Dual, val: np.ndarray, f1: np.ndarray) -> Dual:
    return Dual(
        np.asarray(val, dtype=np.float64),
        np.asarray(_bx(f1) * x.g, dtype=np.float64),
    )


def _unary_d2(
    x: Dual2, val: np.ndarray, f1: np.ndarray, f2: np.ndarray
) -> Dual2:
    full = x.is_full_hessian
    g = _bx(f1) * x.g
    h = _bxh(f1, full) * x.h + _bxh(f2, full) * _gg(x.g, x.g, full)
    return Dual2(
        np.asarray(val, dtype=np.float64),
        np.asarray(g, dtype=np.float64),
        np.asarray(h, dtype=np.float64),
    )


def _div(a: Any, b: Any) -> Dual | Dual2 | np.ndarray:
    if isinstance(b, Dual2):
        inv = 1.0 / b.v
        recip = _unary_d2(b, inv, -inv * inv, 2.0 * inv * inv * inv)
        return _mul(a, recip)
    if isinstance(b, Dual):
        inv = 1.0 / b.v
        recip1 = _unary_d1(b, inv, -inv * inv)
        return _mul(a, recip1)
    return _mul(
        a, np.asarray(1.0 / np.asarray(b, dtype=np.float64), dtype=np.float64)
    )


def _pow(x: Any, p: Any) -> Dual | Dual2 | np.ndarray:
    if isinstance(p, (Dual, Dual2)):
        msg = "dual-typed exponents are not supported"
        raise TypeError(msg)
    exponent = float(p)
    if isinstance(x, Dual2):
        val = x.v**exponent
        f1 = exponent * x.v ** (exponent - 1.0)
        f2 = exponent * (exponent - 1.0) * x.v ** (exponent - 2.0)
        return _unary_d2(x, np.asarray(val, dtype=np.float64), f1, f2)
    if isinstance(x, Dual):
        val = x.v**exponent
        f1 = exponent * x.v ** (exponent - 1.0)
        return _unary_d1(x, np.asarray(val, dtype=np.float64), f1)
    return np.asarray(
        np.asarray(x, dtype=np.float64) ** exponent, dtype=np.float64
    )


def dual_exp(x: Any) -> Dual | Dual2 | np.ndarray:
    """Differentiable exponential function."""
    xv = np.asarray(
        x.v if isinstance(x, (Dual, Dual2)) else x, dtype=np.float64
    )
    e = np.asarray(np.exp(xv), dtype=np.float64)
    if isinstance(x, Dual2):
        return _unary_d2(x, e, e, e)
    if isinstance(x, Dual):
        return _unary_d1(x, e, e)
    return e


def dual_log(x: Any) -> Dual | Dual2 | np.ndarray:
    """Differentiable natural logarithm."""
    xv = np.asarray(
        x.v if isinstance(x, (Dual, Dual2)) else x, dtype=np.float64
    )
    val = np.asarray(np.log(xv), dtype=np.float64)
    inv = 1.0 / xv
    if isinstance(x, Dual2):
        return _unary_d2(x, val, inv, -inv * inv)
    if isinstance(x, Dual):
        return _unary_d1(x, val, inv)
    return val


def dual_sqrt(x: Any) -> Dual | Dual2 | np.ndarray:
    """Differentiable square root."""
    return _pow(x, 0.5)


def dual_erf(x: Any) -> Dual | Dual2 | np.ndarray:
    """Differentiable Gaussian error function."""
    xv = np.asarray(
        x.v if isinstance(x, (Dual, Dual2)) else x, dtype=np.float64
    )
    phi = np.asarray(
        (2.0 / math.sqrt(math.pi)) * np.exp(-xv * xv), dtype=np.float64
    )
    val = np.asarray(erf(xv), dtype=np.float64)
    if isinstance(x, Dual2):
        return _unary_d2(x, val, phi, -2.0 * xv * phi)
    if isinstance(x, Dual):
        return _unary_d1(x, val, phi)
    return val


def dual_norm_cdf(x: Any) -> Dual | Dual2 | np.ndarray:
    """Differentiable standard normal CDF."""
    xv = np.asarray(
        x.v if isinstance(x, (Dual, Dual2)) else x, dtype=np.float64
    )
    pdf = np.asarray(
        np.exp(-0.5 * xv * xv) / math.sqrt(2.0 * math.pi), dtype=np.float64
    )
    val = np.asarray(0.5 * (1.0 + erf(xv / math.sqrt(2.0))), dtype=np.float64)
    if isinstance(x, Dual2):
        return _unary_d2(x, val, pdf, -xv * pdf)
    if isinstance(x, Dual):
        return _unary_d1(x, val, pdf)
    return val


def dual_relu(x: Any) -> Dual | np.ndarray:
    """First-order differentiable ReLU (piecewise-affine subgradient)."""
    if isinstance(x, Dual2):
        msg = "relu is only supported for first-order Dual numbers"
        raise TypeError(msg)
    if isinstance(x, Dual):
        mask = x.v > 0.0
        return Dual(
            np.asarray(np.maximum(x.v, 0.0), dtype=np.float64),
            np.asarray(_bx(mask) * x.g, dtype=np.float64),
        )
    return np.asarray(np.maximum(x, 0.0), dtype=np.float64)


def _dual_reduce(
    x: Any, reducer: typing.Callable[[np.ndarray, int], Any], axis: int = 0
) -> Dual | Dual2 | np.ndarray:
    """Apply a linear reduction (mean or sum) along ``axis``."""
    if isinstance(x, Dual2):
        if x.v.ndim == 0:
            return x
        return Dual2(
            np.asarray(reducer(x.v, axis), dtype=np.float64),
            np.asarray(reducer(x.g, axis), dtype=np.float64),
            np.asarray(reducer(x.h, axis), dtype=np.float64),
        )
    if isinstance(x, Dual):
        if x.v.ndim == 0:
            return x
        return Dual(
            np.asarray(reducer(x.v, axis), dtype=np.float64),
            np.asarray(reducer(x.g, axis), dtype=np.float64),
        )
    return np.asarray(reducer(x, axis), dtype=np.float64)


def dual_mean(x: Any, axis: int = 0) -> Dual | Dual2 | np.ndarray:
    """Differentiable mean reduction along ``axis``."""
    return _dual_reduce(x, np.mean, axis=axis)


def _dual_sum(x: Any, axis: int = 0) -> Dual | Dual2 | np.ndarray:
    """Differentiable sum reduction along ``axis``."""
    return _dual_reduce(x, np.sum, axis=axis)


def _dual_slice(x: Any, idx: int) -> Any:
    """Index element ``idx`` along axis 0 of a 1-D dual or array."""
    if isinstance(x, Dual2):
        return Dual2(x.v[idx], x.g[idx], x.h[idx])
    if isinstance(x, Dual):
        return Dual(x.v[idx], x.g[idx])
    return np.asarray(x[idx], dtype=np.float64)


def _dual_cumsum_exclusive(x: Any) -> Any:
    """Exclusive prefix cumulative sum along axis 0 of a 1-D dual or array."""
    if isinstance(x, Dual2):
        cv = np.cumsum(x.v, axis=0)
        cg = np.cumsum(x.g, axis=0)
        ch = np.cumsum(x.h, axis=0)
        zv = np.zeros((1,), dtype=np.float64)
        zg = np.zeros((1, *x.g.shape[1:]), dtype=np.float64)
        zh = np.zeros((1, *x.h.shape[1:]), dtype=np.float64)
        return Dual2(
            np.concatenate([zv, cv[:-1]], axis=0),
            np.concatenate([zg, cg[:-1]], axis=0),
            np.concatenate([zh, ch[:-1]], axis=0),
        )
    if isinstance(x, Dual):
        cv = np.cumsum(x.v, axis=0)
        cg = np.cumsum(x.g, axis=0)
        zv = np.zeros((1,), dtype=np.float64)
        zg = np.zeros((1, *x.g.shape[1:]), dtype=np.float64)
        return Dual(
            np.concatenate([zv, cv[:-1]], axis=0),
            np.concatenate([zg, cg[:-1]], axis=0),
        )
    arr = np.asarray(x, dtype=np.float64)
    return np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(arr)[:-1]])


# ---------------------------------------------------------------------------
# FX AD price functions
# ---------------------------------------------------------------------------


def _df_domestic(
    params: dict[str, Any],
    fx_model: FXModel,
    maturity_yrs: float,
) -> Any:
    if "domestic_rate_ann" in params:
        return dual_exp(_mul(_neg(params["domestic_rate_ann"]), maturity_yrs))
    return np.asarray(
        fx_model.domestic_discount_factor(maturity_yrs), dtype=np.float64
    )


def _df_foreign(
    params: dict[str, Any],
    fx_model: FXModel,
    maturity_yrs: float,
) -> Any:
    if "foreign_rate_ann" in params:
        return dual_exp(_mul(_neg(params["foreign_rate_ann"]), maturity_yrs))
    return np.asarray(
        fx_model.foreign_discount_factor(maturity_yrs), dtype=np.float64
    )


def _closed_form_forward_price(
    trade: FXForwardTrade,
    fx_model: FXModel,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Price ``N × (F(0, T) - K) × P_d(0, T)`` with differentiated inputs."""
    maturity = trade.maturity_yrs
    strike = trade.strike_fx
    notional = trade.notional

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        spot = params["spot_fx"]
        df_d = _df_domestic(params, fx_model, maturity)
        df_f = _df_foreign(params, fx_model, maturity)
        fwd = _div(_mul(spot, df_f), df_d)
        return _mul(_mul(notional, _add(fwd, _neg(strike))), df_d)

    return price_fn


def _closed_form_option_price(
    trade: FXEuropeanOptionTrade,
    fx_model: FXModel,
    is_call: bool,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Price a Black-76 FX option with differentiated inputs."""
    maturity = trade.maturity_yrs
    strike = trade.strike_fx
    notional = trade.notional
    sqt = math.sqrt(maturity)

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        spot = params["spot_fx"]
        vol = params["fx_vol_ann"]
        df_d = _df_domestic(params, fx_model, maturity)
        df_f = _df_foreign(params, fx_model, maturity)
        fwd = _div(_mul(spot, df_f), df_d)
        vterm = _mul(vol, sqt)
        d1 = _div(
            _add(
                dual_log(_div(fwd, strike)),
                _mul(_mul(_mul(0.5, vol), vol), maturity),
            ),
            vterm,
        )
        d2 = _add(d1, _neg(vterm))
        if is_call:
            pv = _sub(
                _mul(fwd, dual_norm_cdf(d1)),
                _mul(strike, dual_norm_cdf(d2)),
            )
        else:
            pv = _sub(
                _mul(strike, dual_norm_cdf(_neg(d2))),
                _mul(fwd, dual_norm_cdf(_neg(d1))),
            )
        return _mul(notional, _mul(df_d, pv))

    return price_fn


def _monte_carlo_fx_price(
    trade: FXForwardTrade | FXEuropeanOptionTrade,
    draws: np.ndarray,
    is_call: bool | None,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Pathwise FX price on frozen Gaussian draws (terminal GBM)."""
    maturity = trade.maturity_yrs
    strike = trade.strike_fx
    notional = trade.notional
    sqt = math.sqrt(maturity)

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        spot = params["spot_fx"]
        vol = params["fx_vol_ann"]
        rd = params["domestic_rate_ann"]
        rf = params["foreign_rate_ann"]
        drift = _add(_sub(rd, rf), _neg(_mul(_mul(0.5, vol), vol)))
        s_term = _add(_mul(drift, maturity), _mul(_mul(vol, sqt), draws))
        s_t = _mul(spot, dual_exp(s_term))
        if is_call is None:
            payoff = _mul(notional, _sub(s_t, strike))
        elif is_call:
            payoff = _mul(notional, dual_relu(_sub(s_t, strike)))
        else:
            payoff = _mul(notional, dual_relu(_sub(strike, s_t)))
        pv = _mul(dual_exp(_neg(_mul(rd, maturity))), payoff)
        return dual_mean(pv, axis=0)

    return price_fn


def _monte_carlo_fx_std_error(
    trade: FXForwardTrade | FXEuropeanOptionTrade,
    fx_model: GarmanKohlhagenFXModel,
    draws: np.ndarray,
    is_call: bool | None,
) -> float:
    """Standard error of the pathwise FX Monte Carlo price estimate."""
    maturity = trade.maturity_yrs
    strike = trade.strike_fx
    notional = trade.notional
    spot = fx_model.spot_fx
    vol = fx_model.fx_vol_ann
    rd = fx_model.domestic_rate_ann
    rf = fx_model.foreign_rate_ann
    sqt = math.sqrt(maturity)
    drift = rd - rf - 0.5 * vol * vol
    s_t = spot * np.exp(drift * maturity + vol * sqt * draws)
    if is_call is None:
        payoff = notional * (s_t - strike)
    elif is_call:
        payoff = notional * np.maximum(s_t - strike, 0.0)
    else:
        payoff = notional * np.maximum(strike - s_t, 0.0)
    pv = np.exp(-rd * maturity) * payoff
    return float(np.std(pv) / math.sqrt(float(len(draws))))


# ---------------------------------------------------------------------------
# Interest-rate AD price functions
# ---------------------------------------------------------------------------


def _ir_uses_analytical_short_rate_curve(ir_model: InterestRateModel) -> bool:
    """Whether a Vasicek/CIR model derives P(0, T) from scalar params."""
    if not isinstance(ir_model, (VasicekModel, CIRInterestRateModel)):
        return False
    p = ir_model.params
    return p.discount_curve_yrs is None or p.discount_factors is None


def _vasicek_bond_dual(
    t_mat: float,
    kappa: Any,
    theta: Any,
    sigma: Any,
    r0: Any,
) -> Any:
    """Differentiable Vasicek analytical bond price P(0, t_mat)."""
    if t_mat <= 0.0:
        return 1.0
    kappa_val = float(kappa.v if isinstance(kappa, (Dual, Dual2)) else kappa)
    if abs(kappa_val) < 1e-12:
        b_tau: Any = t_mat
        a_tau = dual_exp(
            _add(
                _neg(_mul(theta, t_mat)),
                _mul(_div(_mul(sigma, sigma), 6.0), t_mat**3),
            )
        )
    else:
        b_tau = _div(_sub(1.0, dual_exp(_mul(_neg(kappa), t_mat))), kappa)
        sig2 = _mul(sigma, sigma)
        k2 = _mul(kappa, kappa)
        term1 = _mul(
            _sub(theta, _div(sig2, _mul(2.0, k2))), _sub(b_tau, t_mat)
        )
        term2 = _mul(_div(sig2, _mul(4.0, kappa)), _mul(b_tau, b_tau))
        a_tau = dual_exp(_sub(term1, term2))
    return _mul(a_tau, dual_exp(_neg(_mul(b_tau, r0))))


def _cir_bond_dual(
    t_mat: float,
    kappa: Any,
    theta: Any,
    sigma: Any,
    r0: Any,
) -> Any:
    """Differentiable CIR analytical bond price P(0, t_mat)."""
    if t_mat <= 0.0:
        return 1.0
    sig2 = _mul(sigma, sigma)
    gamma = dual_sqrt(_add(_mul(kappa, kappa), _mul(2.0, sig2)))
    exp_gt = dual_exp(_mul(gamma, t_mat))
    denom = _add(
        _mul(_add(kappa, gamma), _sub(exp_gt, 1.0)),
        _mul(2.0, gamma),
    )
    power = _div(_mul(2.0, _mul(kappa, theta)), sig2)
    num_a = _mul(
        _mul(2.0, gamma),
        dual_exp(_mul(_mul(_add(kappa, gamma), t_mat), 0.5)),
    )
    a_tau = dual_exp(_mul(power, dual_log(_div(num_a, denom))))
    b_tau = _div(_mul(2.0, _sub(exp_gt, 1.0)), denom)
    return _mul(a_tau, dual_exp(_neg(_mul(b_tau, r0))))


def _interp_curve_dual(t: float, grid: np.ndarray, dfs: list[Any]) -> Any:
    """Log-linear interpolation over differentiable pillar discount factors."""
    if t <= float(grid[0]):
        return dfs[0]
    if t >= float(grid[-1]):
        return dfs[-1]
    idx = int(np.searchsorted(grid, t, side="right")) - 1
    idx = max(0, min(idx, len(grid) - 2))
    t0 = float(grid[idx])
    t1 = float(grid[idx + 1])
    w = (t - t0) / max(t1 - t0, 1e-18)
    log_df = _add(
        _mul(1.0 - w, dual_log(dfs[idx])),
        _mul(w, dual_log(dfs[idx + 1])),
    )
    return dual_exp(log_df)


def _ir_discount_factor(
    params: dict[str, Any],
    ir_model: InterestRateModel,
    t: float,
) -> Any:
    """Evaluate P(0, t) as a Dual/Dual2 under the active IR seed parameterization."""
    if t <= 0.0:
        return 1.0
    if "rate_shift_ann" in params:
        p_base = float(ir_model.interpolate_discount_factor(t))
        return _mul(p_base, dual_exp(_neg(_mul(params["rate_shift_ann"], t))))
    grid = ir_model.discount_curve_yrs
    kappa = params["kappa_ann"]
    theta = params["theta_ann"]
    sigma = params["sigma_ann"]
    r0 = params["r0_ann"]
    bond_fn = (
        _vasicek_bond_dual
        if isinstance(ir_model, VasicekModel)
        else _cir_bond_dual
    )
    dfs = [bond_fn(float(g), kappa, theta, sigma, r0) for g in grid]
    return _interp_curve_dual(t, grid, dfs)


def _ir_seed_params(
    ir_model: InterestRateModel,
    *,
    is_swaption: bool = False,
) -> dict[str, float]:
    """Collect scalar sensitivity seeds for an interest-rate model."""
    if is_swaption:
        assert isinstance(ir_model, LGMModel)
        return {
            "rate_shift_ann": 0.0,
            "vol_shift_ann": 0.0,
            "kappa_ann": ir_model.kappa_ann,
        }
    if _ir_uses_analytical_short_rate_curve(ir_model):
        sr_model = typing.cast(VasicekModel | CIRInterestRateModel, ir_model)
        return {
            "r0_ann": sr_model.r0_ann,
            "kappa_ann": sr_model.kappa_ann,
            "theta_ann": sr_model.theta_ann,
            "sigma_ann": sr_model.sigma_ann,
        }
    return {"rate_shift_ann": 0.0}


def _closed_form_fra_price(
    trade: ForwardRateAgreementTrade,
    ir_model: InterestRateModel,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Differentiable analytical FRA price."""
    start = trade.start_yrs
    end = trade.end_yrs
    tau = end - start
    sign = 1.0 if trade.is_payer else -1.0
    fixed = trade.fixed_rate_ann
    notional = trade.notional

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        p_start = _ir_discount_factor(params, ir_model, start)
        p_end = _ir_discount_factor(params, ir_model, end)
        unit = _sub(_sub(p_start, p_end), _mul(fixed * tau, p_end))
        return _mul(notional * sign, unit)

    return price_fn


def _closed_form_irs_price(
    trade: InterestRateSwapTrade,
    ir_model: InterestRateModel,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Differentiable analytical vanilla IRS price."""
    pts = (
        list(trade.payment_times_yrs)
        if isinstance(trade.payment_times_yrs, tuple)
        else trade.payment_times_yrs
    )
    pay_times = _generate_swap_schedule(trade.tenor_yrs, pts, trade.pay_freq_yrs)
    t_starts = np.insert(pay_times[:-1], 0, 0.0)
    tau_vec = pay_times - t_starts
    sign = 1.0 if trade.is_payer else -1.0
    fixed = trade.fixed_rate_ann
    spread = trade.spread_ann
    notional = trade.notional

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        p_ends = [_ir_discount_factor(params, ir_model, float(t)) for t in pay_times]
        p_first = _ir_discount_factor(params, ir_model, float(t_starts[0]))
        annuity: Any = 0.0
        for tau, p_e in zip(tau_vec, p_ends, strict=True):
            annuity = _add(annuity, _mul(float(tau), p_e))
        float_clean = _sub(p_first, p_ends[-1])
        float_leg = _add(float_clean, _mul(spread, annuity))
        fixed_leg = _mul(fixed, annuity)
        return _mul(notional * sign, _sub(float_leg, fixed_leg))

    return price_fn


def _lgm_h_dual(kappa: Any, t: float) -> Any:
    """Differentiable LGM H-function ``(1 - exp(-kappa*t)) / kappa``."""
    kappa_val = float(kappa.v if isinstance(kappa, (Dual, Dual2)) else kappa)
    if abs(kappa_val) < 1e-12:
        return np.asarray(t, dtype=np.float64)
    return _div(_sub(1.0, dual_exp(_mul(_neg(kappa), t))), kappa)


def _lgm_zeta_dual(
    ir_model: LGMModel,
    t: np.ndarray | float,
    kappa: Any,
    vol_shift: Any,
) -> Any:
    """Differentiable LGM accumulated variance ``zeta(t)``."""
    t_arr = np.asarray(t, dtype=np.float64)
    kappa_val = float(kappa.v if isinstance(kappa, (Dual, Dual2)) else kappa)
    zeta_val: Any = np.zeros_like(t_arr, dtype=np.float64)
    s_prev = 0.0
    for sig_base, grid_end in zip(
        ir_model.sigma_values_ann, ir_model.sigma_grid_yrs, strict=True
    ):
        s_start = np.minimum(s_prev, t_arr)
        s_end = np.minimum(float(grid_end), t_arr)
        ds = np.maximum(s_end - s_start, 0.0)
        sig = _add(float(sig_base), vol_shift)
        sig2 = _mul(sig, sig)
        if abs(kappa_val) < 1e-12:
            zeta_val = _add(zeta_val, _mul(sig2, ds))
        else:
            exp_diff = _sub(
                dual_exp(_mul(_mul(-2.0, kappa), t_arr - s_end)),
                dual_exp(_mul(_mul(-2.0, kappa), t_arr - s_start)),
            )
            zeta_val = _add(zeta_val, _mul(_div(sig2, _mul(2.0, kappa)), exp_diff))
        s_prev = float(grid_end)
    return zeta_val


def _lgm_state_moments_dual(
    ir_model: LGMModel,
    t: float,
    kappa: Any,
    vol_shift: Any,
) -> tuple[Any, Any, Any, Any]:
    """Differentiable ``(var_x, var_i, cov_ix, psi2)`` on the 601-point grid."""
    grid = np.linspace(0.0, t, 601)
    weights = np.ones_like(grid) * (grid[1] - grid[0])
    weights[0] *= 0.5
    weights[-1] *= 0.5

    zeta_vals = _lgm_zeta_dual(ir_model, grid, kappa, vol_shift)
    var_x = _dual_slice(zeta_vals, -1)

    psi1 = _dual_sum(_mul(weights, zeta_vals), axis=0)
    exp_kt = dual_exp(_mul(_neg(kappa), grid))
    psi2 = _dual_sum(_mul(weights, _mul(zeta_vals, _mul(exp_kt, exp_kt))), axis=0)
    cov_ix = _mul(dual_exp(_mul(_neg(kappa), t)), psi1)

    f = _mul(exp_kt, exp_kt)
    wg = _mul(weights, zeta_vals)
    pref = _dual_cumsum_exclusive(wg)
    term_off = _mul(2.0, _mul(_mul(weights, f), pref))
    term_diag = _mul(_mul(weights * weights, f), zeta_vals)
    var_i = _dual_sum(_add(term_off, term_diag), axis=0)
    return (var_x, var_i, cov_ix, psi2)


def _lgm_swaption_ad_price(
    trade: SwaptionTrade,
    ir_model: LGMModel,
) -> tuple[
    typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray],
    typing.Callable[[dict[str, float]], np.ndarray] | None,
]:
    """Differentiable exact LGM European swaption pricer + boundary Hessian."""
    expiry = trade.expiry_yrs
    n_periods = max(1, round(trade.swap_tenor_yrs / trade.pay_freq_yrs))
    actual_freq = trade.swap_tenor_yrs / n_periods
    payment_times = np.array(
        [expiry + actual_freq * (k + 1) for k in range(n_periods)],
        dtype=np.float64,
    )
    notional = trade.notional
    strike = trade.fixed_rate_ann
    sign = 1.0 if trade.is_payer else -1.0

    def eval_swap_value(
        x: Any,
        p_0_exp: Any,
        p_0_pay: list[Any],
        h_exp: Any,
        h_pay: list[Any],
        zeta_exp: Any,
    ) -> Any:
        annuity_x: Any = 0.0
        p_last: Any = 0.0
        for t_idx in range(n_periods):
            dh = _sub(h_pay[t_idx], h_exp)
            dh2 = _sub(_mul(h_pay[t_idx], h_pay[t_idx]), _mul(h_exp, h_exp))
            exponent = _sub(_neg(_mul(dh, x)), _mul(0.5, _mul(dh2, zeta_exp)))
            bond = _mul(_div(p_0_pay[t_idx], p_0_exp), dual_exp(exponent))
            annuity_x = _add(annuity_x, _mul(actual_freq, bond))
            if t_idx == n_periods - 1:
                p_last = bond
        val = _sub(_sub(1.0, p_last), _mul(strike, annuity_x))
        return val if trade.is_payer else _neg(val)

    # Precompute primal boundary if expiry > 0 and var_x > 0
    boundary = float("nan")
    breaks: list[float] = []
    if expiry > 0.0 and ir_model.zeta(expiry) > 0.0:
        var_x0 = ir_model.zeta(expiry)
        sigma_x0 = math.sqrt(var_x0)
        half_width = 14.0 * sigma_x0
        x_grid = np.linspace(-half_width, half_width, 401)
        p_exp0 = float(ir_model.interpolate_discount_factor(expiry))
        p_pay0 = [
            float(ir_model.interpolate_discount_factor(float(t)))
            for t in payment_times
        ]
        h_exp0 = float(ir_model.h_function(expiry))
        h_pay0 = [float(ir_model.h_function(float(t))) for t in payment_times]

        def primal_swap_val(x_val: np.ndarray | float) -> np.ndarray:
            bond_vals = [
                (p_pay0[i] / p_exp0)
                * np.exp(
                    -(h_pay0[i] - h_exp0) * np.asarray(x_val, dtype=np.float64)
                    - 0.5 * (h_pay0[i] ** 2 - h_exp0**2) * var_x0
                )
                for i in range(n_periods)
            ]
            ann_x = actual_freq * sum(bond_vals)
            raw = (1.0 - bond_vals[-1]) - strike * ann_x
            return np.asarray(raw if trade.is_payer else -raw, dtype=np.float64)

        grid_vals = primal_swap_val(x_grid)
        signs = np.sign(grid_vals)
        changes = np.where(np.diff(signs) != 0)[0]
        if changes.size > 0:
            i0 = int(changes[0])
            boundary = float(
                brentq(
                    lambda xv: float(primal_swap_val(xv)),
                    float(x_grid[i0]),
                    float(x_grid[i0 + 1]),
                    xtol=1e-13,
                )
            )
        else:
            boundary = _first_sign_change(grid_vals, x_grid)
        breaks = [float(x_grid[0])]
        if np.isfinite(boundary) and x_grid[0] < boundary < x_grid[-1]:
            breaks.append(boundary)
        breaks.append(float(x_grid[-1]))

    gl_nodes, gl_weights = leggauss(90)

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        kappa = params["kappa_ann"]
        vol_shift = params["vol_shift_ann"]
        p_0_exp = _ir_discount_factor(params, ir_model, expiry)
        p_0_pay = [
            _ir_discount_factor(params, ir_model, float(t))
            for t in payment_times
        ]

        if expiry <= 0.0:
            annuity_0: Any = 0.0
            for p_e in p_0_pay:
                annuity_0 = _add(annuity_0, _mul(actual_freq, p_e))
            swap_0 = _sub(_sub(p_0_exp, p_0_pay[-1]), _mul(strike, annuity_0))
            signed_0 = swap_0 if trade.is_payer else _neg(swap_0)
            signed_val = float(
                signed_0.v if isinstance(signed_0, (Dual, Dual2)) else signed_0
            )
            if signed_val > 0.0:
                return _mul(notional, signed_0)
            return _mul(0.0, signed_0)

        h_exp = _lgm_h_dual(kappa, expiry)
        h_pay = [_lgm_h_dual(kappa, float(t)) for t in payment_times]
        var_x, var_i, cov_ix, psi2 = _lgm_state_moments_dual(
            ir_model, expiry, kappa, vol_shift
        )
        var_x_primal = float(var_x.v if isinstance(var_x, (Dual, Dual2)) else var_x)

        if var_x_primal <= 0.0:
            payoff = eval_swap_value(
                0.0, p_0_exp, p_0_pay, h_exp, h_pay, var_x
            )
            pay_val = float(
                payoff.v if isinstance(payoff, (Dual, Dual2)) else payoff
            )
            disc = _mul(p_0_exp, dual_exp(_mul(-0.5, psi2)))
            if pay_val > 0.0:
                return _mul(notional, _mul(disc, payoff))
            return _mul(0.0, _mul(disc, payoff))

        slope = _div(cov_ix, var_x)
        cond_var = _sub(var_i, _mul(slope, cov_ix))
        sigma_x = dual_sqrt(var_x)

        total: Any = _mul(0.0, p_0_exp)
        for left, right in itertools.pairwise(breaks):
            mid = 0.5 * (left + right)
            half = 0.5 * (right - left)
            points = mid + half * gl_nodes
            swap_pts = eval_swap_value(
                points, p_0_exp, p_0_pay, h_exp, h_pay, var_x
            )
            swap_v = (
                swap_pts.v if isinstance(swap_pts, (Dual, Dual2)) else swap_pts
            )
            mask = (swap_v > 0.0).astype(np.float64)
            if not np.any(mask):
                continue
            z_pts = _div(points, sigma_x)
            density = _div(
                dual_exp(_mul(-0.5, _mul(z_pts, z_pts))),
                _mul(sigma_x, math.sqrt(2.0 * math.pi)),
            )
            disc_given_x = _mul(
                p_0_exp,
                dual_exp(
                    _sub(
                        _add(_neg(_mul(slope, points)), _mul(0.5, cond_var)),
                        _mul(0.5, psi2),
                    )
                ),
            )
            integrand = _mul(_mul(density, disc_given_x), swap_pts)
            panel = _dual_sum(_mul(half * gl_weights * mask, integrand), axis=0)
            total = _add(total, panel)
        return _mul(notional, total)

    def boundary_hessian_fn(base_params: dict[str, float]) -> np.ndarray:
        """Exact distributional boundary-movement contribution to Hessian."""
        n_seeds = len(base_params)
        if not (
            expiry > 0.0
            and np.isfinite(boundary)
            and len(breaks) == 3
        ):
            return np.zeros((n_seeds, n_seeds), dtype=np.float64)

        seeds = tuple(base_params)
        ad_p: dict[str, Any] = {}
        for i, name in enumerate(seeds):
            unit = np.zeros(n_seeds, dtype=np.float64)
            unit[i] = 1.0
            ad_p[name] = Dual(base_params[name], unit)

        kappa = ad_p["kappa_ann"]
        vol_shift = ad_p["vol_shift_ann"]
        p_0_exp = _ir_discount_factor(ad_p, ir_model, expiry)
        p_0_pay = [
            _ir_discount_factor(ad_p, ir_model, float(t)) for t in payment_times
        ]
        h_exp = _lgm_h_dual(kappa, expiry)
        h_pay = [_lgm_h_dual(kappa, float(t)) for t in payment_times]
        var_x, var_i, cov_ix, psi2 = _lgm_state_moments_dual(
            ir_model, expiry, kappa, vol_shift
        )

        g_b = eval_swap_value(boundary, p_0_exp, p_0_pay, h_exp, h_pay, var_x)
        grad_g = np.asarray(g_b.g, dtype=np.float64)

        var_x_f = float(var_x.v)
        sigma_x_f = math.sqrt(var_x_f)
        slope_f = float(cov_ix.v) / var_x_f
        cond_f = float(var_i.v) - slope_f * float(cov_ix.v)
        psi2_f = float(psi2.v)
        p_exp_f = float(p_0_exp.v)
        density_f = math.exp(-0.5 * (boundary / sigma_x_f) ** 2) / (
            sigma_x_f * math.sqrt(2.0 * math.pi)
        )
        disc_f = p_exp_f * math.exp(
            -slope_f * boundary + 0.5 * cond_f - 0.5 * psi2_f
        )
        w_star = density_f * disc_f

        h_exp_f = float(h_exp.v)
        g_x = 0.0
        for t_idx in range(n_periods):
            dh_f = float(h_pay[t_idx].v) - h_exp_f
            dh2_f = float(h_pay[t_idx].v) ** 2 - h_exp_f**2
            bond_f = (float(p_0_pay[t_idx].v) / p_exp_f) * math.exp(
                -dh_f * boundary - 0.5 * dh2_f * var_x_f
            )
            weight = strike * actual_freq + (1.0 if t_idx == n_periods - 1 else 0.0)
            g_x += sign * weight * dh_f * bond_f

        if abs(g_x) <= 1e-18:
            return np.zeros((n_seeds, n_seeds), dtype=np.float64)
        return (notional * w_star / abs(g_x)) * np.outer(grad_g, grad_g)

    return price_fn, boundary_hessian_fn


# ---------------------------------------------------------------------------
# Inflation AD price functions
# ---------------------------------------------------------------------------


def _inflation_nominal_df(
    params: dict[str, Any],
    model: InflationModel,
    t: float,
) -> Any:
    """Evaluate nominal discount factor P_n(0, t) with shift sensitivity."""
    if t <= 0.0:
        return 1.0
    if isinstance(model, BlackInflationModel):
        p_base = float(model.interpolate_nominal_df(t))
    elif isinstance(model, JarrowYildirimModel):
        p_base = float(model.nominal_ir_model.interpolate_discount_factor(t))
    else:
        msg = (
            f"Unsupported InflationModel {type(model).__name__}; expected "
            "BlackInflationModel or JarrowYildirimModel"
        )
        raise TypeError(msg)
    return _mul(p_base, dual_exp(_neg(_mul(params["nominal_rate_shift_ann"], t))))


def _inflation_real_df(
    params: dict[str, Any],
    model: InflationModel,
    t: float,
) -> Any:
    """Evaluate real discount factor P_r(0, t) with shift sensitivity."""
    if t <= 0.0:
        return 1.0
    if isinstance(model, BlackInflationModel):
        p_base = float(model.interpolate_real_df(t))
    elif isinstance(model, JarrowYildirimModel):
        p_base = float(model.real_ir_model.interpolate_discount_factor(t))
    else:
        msg = (
            f"Unsupported InflationModel {type(model).__name__}; expected "
            "BlackInflationModel or JarrowYildirimModel"
        )
        raise TypeError(msg)
    return _mul(p_base, dual_exp(_neg(_mul(params["real_rate_shift_ann"], t))))


def _inflation_seed_params(model: InflationModel) -> dict[str, float]:
    """Collect scalar sensitivity seeds for an inflation model."""
    return {
        "nominal_rate_shift_ann": 0.0,
        "real_rate_shift_ann": 0.0,
        "cpi_vol_ann": float(model.cpi_vol_ann),  # type: ignore[attr-defined]
    }


def _jy_total_variance_dual(
    model: JarrowYildirimModel,
    maturity_yrs: float,
    cpi_vol: Any,
) -> Any:
    """Differentiable Jarrow-Yildirim integrated forward CPI variance V^2(T)."""
    sig_n = 0.0
    kappa_n = 0.0
    if isinstance(model.nominal_ir_model, LGMModel):
        kappa_n = model.nominal_ir_model.kappa_ann
        sig_n = model.nominal_ir_model.sigma_at(maturity_yrs / 2.0)
    elif isinstance(model.nominal_ir_model, HullWhite1FModel):
        kappa_n = model.nominal_ir_model.a_ann
        sig_n = model.nominal_ir_model.sigma_ann

    sig_r = 0.0
    kappa_r = 0.0
    if isinstance(model.real_ir_model, LGMModel):
        kappa_r = model.real_ir_model.kappa_ann
        sig_r = model.real_ir_model.sigma_at(maturity_yrs / 2.0)
    elif isinstance(model.real_ir_model, HullWhite1FModel):
        kappa_r = model.real_ir_model.a_ann
        sig_r = model.real_ir_model.sigma_ann

    if sig_n == 0.0 and sig_r == 0.0:
        return _mul(_mul(cpi_vol, cpi_vol), maturity_yrs)

    n_steps = 100
    t_grid = np.linspace(0.0, maturity_yrs, n_steps + 1)
    dt_int = maturity_yrs / n_steps
    rho_n_r = float(model.correlation_matrix[0, 1])
    rho_n_i = float(model.correlation_matrix[0, 2])
    rho_r_i = float(model.correlation_matrix[1, 2])

    ir_var_sum = 0.0
    cross_coeff_sum = 0.0
    for idx in range(n_steps):
        t_mid = 0.5 * (float(t_grid[idx]) + float(t_grid[idx + 1]))
        tau = maturity_yrs - t_mid
        b_n = (
            (1.0 - math.exp(-kappa_n * tau)) / kappa_n
            if abs(kappa_n) > 1e-10
            else tau
        )
        b_r = (
            (1.0 - math.exp(-kappa_r * tau)) / kappa_r
            if abs(kappa_r) > 1e-10
            else tau
        )
        v_n = sig_n * b_n
        v_r = -sig_r * b_r
        ir_var_sum += (v_n**2 + v_r**2 + 2.0 * v_n * v_r * rho_n_r) * dt_int
        cross_coeff_sum += (2.0 * v_n * rho_n_i + 2.0 * v_r * rho_r_i) * dt_int

    return _add(
        _add(ir_var_sum, _mul(cross_coeff_sum, cpi_vol)),
        _mul(_mul(cpi_vol, cpi_vol), maturity_yrs),
    )


def _jy_unit_real_cpi_covariance(
    model: JarrowYildirimModel,
    start_yrs: float,
    end_yrs: float,
    horizon_yrs: float,
) -> float:
    """Unit (per-cpi_vol) integrated real-rate / CPI covariance over [s, t]."""
    if end_yrs <= start_yrs:
        return 0.0
    kappa_ann, sigma_fn = _ir_b_kernel_profile(model.real_ir_model)
    rho_r_i = float(model.correlation_matrix[1, 2])
    n_steps = 100
    grid = np.linspace(start_yrs, end_yrs, n_steps + 1)
    dt_int = (end_yrs - start_yrs) / n_steps
    total = 0.0
    for idx in range(n_steps):
        t_mid = 0.5 * (float(grid[idx]) + float(grid[idx + 1]))
        b_val = _b_function_kernel(kappa_ann, t_mid, horizon_yrs)
        total += sigma_fn(t_mid) * rho_r_i * b_val * dt_int
    return float(total)


def _closed_form_zcis_price(
    trade: ZeroCouponInflationSwapTrade,
    model: InflationModel,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Differentiable analytical ZCIS price."""
    maturity = trade.maturity_yrs
    k_comp = (1.0 + trade.strike_rate_ann) ** maturity - 1.0
    sign = 1.0 if trade.is_payer else -1.0
    notional = trade.notional

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        p_nom = _inflation_nominal_df(params, model, maturity)
        p_real = _inflation_real_df(params, model, maturity)
        fwd_float = _sub(_div(p_real, p_nom), 1.0)
        return _mul(notional * sign, _mul(p_nom, _sub(fwd_float, k_comp)))

    return price_fn


def _closed_form_yoy_price(
    trade: YearOnYearInflationSwapTrade,
    model: InflationModel,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Differentiable analytical Year-on-Year Inflation Swap price."""
    pay_times = np.sort(np.asarray(trade.payment_times_yrs, dtype=np.float64))
    sign = 1.0 if trade.is_payer else -1.0
    fixed = trade.fixed_rate_ann
    notional = trade.notional

    jy_period_consts: list[tuple[float, float]] = []
    if isinstance(model, JarrowYildirimModel):
        prev_t = 0.0
        for curr_t_val in pay_times:
            curr_t = float(curr_t_val)
            lam_end = _integrated_real_rate_variance(
                model.real_ir_model, 0.0, curr_t, curr_t
            )
            lam_start = _integrated_real_rate_variance(
                model.real_ir_model, 0.0, prev_t, prev_t
            )
            var_cond = _integrated_real_rate_variance(
                model.real_ir_model, prev_t, curr_t, curr_t
            )
            ir_expo = -0.5 * lam_end + 0.5 * lam_start + 0.5 * var_cond
            unit_cov = _jy_unit_real_cpi_covariance(model, prev_t, curr_t, curr_t)
            jy_period_consts.append((ir_expo, unit_cov))
            prev_t = curr_t

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        cpi_vol = params["cpi_vol_ann"]
        total_pv: Any = 0.0
        prev_t = 0.0
        for idx, curr_t_val in enumerate(pay_times):
            curr_t = float(curr_t_val)
            d_period = curr_t - prev_t
            p_nom_prev = _inflation_nominal_df(params, model, prev_t)
            p_real_prev = _inflation_real_df(params, model, prev_t)
            p_nom_curr = _inflation_nominal_df(params, model, curr_t)
            p_real_curr = _inflation_real_df(params, model, curr_t)
            fwd_prev = _div(p_real_prev, p_nom_prev)
            fwd_curr = _div(p_real_curr, p_nom_curr)
            naive_return = _div(fwd_curr, fwd_prev)
            if jy_period_consts:
                ir_expo, unit_cov = jy_period_consts[idx]
                adj = dual_exp(_sub(ir_expo, _mul(unit_cov, cpi_vol)))
                adj_return = _mul(naive_return, adj)
            else:
                adj_return = naive_return
            net_unit = _sub(_sub(adj_return, 1.0), fixed * d_period)
            total_pv = _add(total_pv, _mul(p_nom_curr, net_unit))
            prev_t = curr_t
        return _mul(notional * sign, total_pv)

    return price_fn


def _closed_form_cpi_option_price(
    trade: CPIOptionTrade,
    model: InflationModel,
    is_call: bool,
) -> typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray]:
    """Differentiable analytical Black/Jarrow-Yildirim CPI option price."""
    maturity = trade.maturity_yrs
    k_comp = (1.0 + trade.strike_rate_ann) ** maturity
    notional = trade.notional
    sqt = math.sqrt(maturity)

    def price_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        p_nom = _inflation_nominal_df(params, model, maturity)
        p_real = _inflation_real_df(params, model, maturity)
        fwd_ratio = _div(p_real, p_nom)
        cpi_vol = params["cpi_vol_ann"]
        if isinstance(model, JarrowYildirimModel):
            tot_var = _jy_total_variance_dual(model, maturity, cpi_vol)
        else:
            total_std_lin = _mul(cpi_vol, sqt)
            tot_var = _mul(total_std_lin, total_std_lin)

        tot_var_val = float(
            tot_var.v if isinstance(tot_var, (Dual, Dual2)) else tot_var
        )
        if tot_var_val < 1e-24:
            fwd_val = float(
                fwd_ratio.v
                if isinstance(fwd_ratio, (Dual, Dual2))
                else fwd_ratio
            )
            diff = (
                _sub(fwd_ratio, k_comp)
                if is_call
                else _sub(k_comp, fwd_ratio)
            )
            in_money = (fwd_val > k_comp) if is_call else (k_comp > fwd_val)
            masked = diff if in_money else _mul(0.0, diff)
            return _mul(notional, _mul(p_nom, masked))
        total_std = dual_sqrt(tot_var)

        d1 = _div(
            _add(dual_log(_div(fwd_ratio, k_comp)), _mul(0.5, tot_var)),
            total_std,
        )
        d2 = _sub(d1, total_std)
        if is_call:
            pv = _sub(
                _mul(fwd_ratio, dual_norm_cdf(d1)),
                _mul(k_comp, dual_norm_cdf(d2)),
            )
        else:
            pv = _sub(
                _mul(k_comp, dual_norm_cdf(_neg(d2))),
                _mul(fwd_ratio, dual_norm_cdf(_neg(d1))),
            )
        return _mul(notional, _mul(p_nom, pv))

    return price_fn


def _monte_carlo_inflation_price(
    trade: ZeroCouponInflationSwapTrade | YearOnYearInflationSwapTrade | CPIOptionTrade,
    model: BlackInflationModel,
    draws: np.ndarray,
    is_call: bool | None,
) -> tuple[typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray], float]:
    """Pathwise Monte Carlo inflation pricer on frozen QMC draws + std_error."""
    notional = trade.notional
    cpi_vol_f = model.cpi_vol_ann

    if isinstance(trade, YearOnYearInflationSwapTrade):
        pay_times = np.sort(np.asarray(trade.payment_times_yrs, dtype=np.float64))
        sign = 1.0 if trade.is_payer else -1.0
        fixed = trade.fixed_rate_ann

        # Compute primal std_error
        pv_paths = np.zeros(draws.shape[0], dtype=np.float64)
        prev_t = 0.0
        for idx, curr_t_val in enumerate(pay_times):
            curr_t = float(curr_t_val)
            dt = curr_t - prev_t
            p_n = float(model.interpolate_nominal_df(curr_t))
            fwd_ratio = model.forward_cpi(curr_t) / max(
                model.forward_cpi(prev_t), 1e-18
            )
            ret = fwd_ratio * np.exp(
                -0.5 * cpi_vol_f * cpi_vol_f * dt
                + cpi_vol_f * math.sqrt(dt) * draws[:, idx]
            )
            pv_paths += notional * sign * p_n * ((ret - 1.0) - fixed * dt)
            prev_t = curr_t
        std_error = float(np.std(pv_paths) / math.sqrt(float(draws.shape[0])))

        def yoy_mc_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
            cpi_vol = params["cpi_vol_ann"]
            total_pv: Any = 0.0
            prev = 0.0
            for idx, curr_t_val in enumerate(pay_times):
                curr_t = float(curr_t_val)
                dt = curr_t - prev
                p_n_prev = _inflation_nominal_df(params, model, prev)
                p_r_prev = _inflation_real_df(params, model, prev)
                p_n_curr = _inflation_nominal_df(params, model, curr_t)
                p_r_curr = _inflation_real_df(params, model, curr_t)
                fwd_r = _div(_div(p_r_curr, p_n_curr), _div(p_r_prev, p_n_prev))
                expo = _add(
                    _mul(-0.5 * dt, _mul(cpi_vol, cpi_vol)),
                    _mul(_mul(cpi_vol, math.sqrt(dt)), draws[:, idx]),
                )
                ret = _mul(fwd_r, dual_exp(expo))
                net = _sub(_sub(ret, 1.0), fixed * dt)
                total_pv = _add(total_pv, _mul(p_n_curr, net))
                prev = curr_t
            return dual_mean(_mul(notional * sign, total_pv), axis=0)

        return yoy_mc_fn, std_error

    # Terminal single-step ZCIS or CPI Option
    maturity = trade.maturity_yrs
    sqt = math.sqrt(maturity)
    z = draws[:, 0]
    p_n_0 = float(model.interpolate_nominal_df(maturity))
    p_r_0 = float(model.interpolate_real_df(maturity))
    ratio_0 = (p_r_0 / max(p_n_0, 1e-18)) * np.exp(
        -0.5 * cpi_vol_f * cpi_vol_f * maturity + cpi_vol_f * sqt * z
    )
    if isinstance(trade, ZeroCouponInflationSwapTrade):
        k_comp_zcis = (1.0 + trade.strike_rate_ann) ** maturity - 1.0
        sign = 1.0 if trade.is_payer else -1.0
        pv0 = notional * sign * p_n_0 * ((ratio_0 - 1.0) - k_comp_zcis)
    else:
        k_comp_opt = (1.0 + trade.strike_rate_ann) ** maturity
        intr = (
            np.maximum(ratio_0 - k_comp_opt, 0.0)
            if is_call
            else np.maximum(k_comp_opt - ratio_0, 0.0)
        )
        pv0 = notional * p_n_0 * intr
    std_error = float(np.std(pv0) / math.sqrt(float(len(z))))

    def term_mc_fn(params: dict[str, Any]) -> Dual | Dual2 | np.ndarray:
        p_nom = _inflation_nominal_df(params, model, maturity)
        p_real = _inflation_real_df(params, model, maturity)
        cpi_vol = params["cpi_vol_ann"]
        expo = _add(
            _mul(-0.5 * maturity, _mul(cpi_vol, cpi_vol)),
            _mul(_mul(cpi_vol, sqt), z),
        )
        ratio = _mul(_div(p_real, p_nom), dual_exp(expo))
        if isinstance(trade, ZeroCouponInflationSwapTrade):
            k_comp = (1.0 + trade.strike_rate_ann) ** maturity - 1.0
            sign_zc = 1.0 if trade.is_payer else -1.0
            payoff = _mul(
                notional * sign_zc, _sub(_sub(ratio, 1.0), k_comp)
            )
        else:
            k_comp = (1.0 + trade.strike_rate_ann) ** maturity
            diff = _sub(ratio, k_comp) if is_call else _sub(k_comp, ratio)
            payoff = _mul(notional, dual_relu(diff))
        return dual_mean(_mul(p_nom, payoff), axis=0)

    return term_mc_fn, std_error


# ---------------------------------------------------------------------------
# Greeks driver
# ---------------------------------------------------------------------------


def _model_uses_curve_discounting(fx_model: FXModel) -> bool:
    """Whether an FX model discounts with configured curves instead of flat rates."""
    params_obj = getattr(fx_model, "_params", None)
    if params_obj is None:
        return False
    for name in ("discount_curve_domestic_yrs", "discount_curve_foreign_yrs"):
        if getattr(params_obj, name, None) is not None:
            return True
    return False


def _fx_seed_params(
    fx_model: FXModel,
    *,
    include_rate_seeds: bool,
) -> dict[str, float]:
    """Collect the scalar sensitivity-seed parameters an FX model exposes."""
    out: dict[str, float] = {}
    curve_mode = _model_uses_curve_discounting(fx_model)
    for name in (
        "spot_fx",
        "fx_vol_ann",
        "domestic_rate_ann",
        "foreign_rate_ann",
    ):
        if (
            name in ("domestic_rate_ann", "foreign_rate_ann")
            and curve_mode
            and not include_rate_seeds
        ):
            continue
        if hasattr(fx_model, name):
            value = float(getattr(fx_model, name))
            if math.isfinite(value):
                out[name] = value
    return out


def _run_forward_ad(
    price_fn: typing.Callable[[dict[str, Any]], Dual | Dual2 | np.ndarray],
    params: dict[str, float],
    seeds: tuple[str, ...],
    order: int,
    boundary_hessian_fn: typing.Callable[[dict[str, float]], np.ndarray] | None = None,
) -> tuple[float, dict[str, float], dict[str, dict[str, float]] | None]:
    """Evaluate a differentiated price function and extract gradient & Hessian."""
    n_seeds = len(seeds)
    ad_params: dict[str, Any] = dict(params)
    for i, name in enumerate(seeds):
        base = np.asarray(params[name], dtype=np.float64)
        unit = np.zeros(n_seeds, dtype=np.float64)
        unit[i] = 1.0
        if order == 2:
            ad_params[name] = Dual2(
                base, unit, np.zeros((n_seeds, n_seeds), dtype=np.float64)
            )
        else:
            ad_params[name] = Dual(base, unit)
    out = price_fn(ad_params)
    if not isinstance(out, (Dual, Dual2)):
        msg = "price function did not return a dual number"
        raise TypeError(msg)
    price = float(np.asarray(out.v))
    grads = {name: float(out.g[i]) for i, name in enumerate(seeds)}
    hess: dict[str, dict[str, float]] | None = None
    if order == 2 and isinstance(out, Dual2):
        h_mat = np.asarray(out.h, dtype=np.float64).copy()
        if boundary_hessian_fn is not None:
            h_mat = h_mat + boundary_hessian_fn(params)
        hess = {
            s_i: {s_j: float(h_mat[i, j]) for j, s_j in enumerate(seeds)}
            for i, s_i in enumerate(seeds)
        }
    return price, grads, hess


def _draw_qmc(
    n_paths: int,
    dimension: int,
    random_type: RandomSequenceType | str,
    seed: int | None,
    scramble: bool,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Generate frozen normal draws for pathwise Monte Carlo Greeks."""
    return generate_normal_draws(
        n_paths=n_paths,
        dimension=dimension,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
        rng=rng,
        use_cache=True,
    )


def _compute_fx_greeks(
    trade: FXForwardTrade | FXEuropeanOptionTrade,
    model: ModelInput,
    *,
    is_mc: bool,
    n_paths: int,
    random_type: RandomSequenceType | str,
    seed: int | None,
    scramble: bool,
    rng: np.random.Generator | None,
) -> GreeksResult:
    if isinstance(model, (InterestRateModel, LGMParams, InflationModel)):
        msg = f"FX trade requires an FXModel, got {type(model).__name__}"
        raise TypeError(msg)
    if not isinstance(model, FXModel) and not hasattr(model, "model_name"):
        msg = f"FX trade requires an FXModel, got {type(model).__name__}"
        raise TypeError(msg)
    fx_model = typing.cast(FXModel, model)

    is_call = (
        _option_is_call(trade.option_type)
        if isinstance(trade, FXEuropeanOptionTrade)
        else None
    )
    params = _fx_seed_params(fx_model, include_rate_seeds=is_mc)
    if "spot_fx" not in params:
        msg = f"{fx_model.model_name} does not expose a spot_fx sensitivity seed"
        raise ValueError(msg)
    seeds = tuple(params)

    if is_mc and not isinstance(fx_model, GarmanKohlhagenFXModel):
        msg = (
            "pathwise (monte_carlo) Greeks require the terminal-GBM "
            f"GarmanKohlhagenFXModel, got {fx_model.model_name}"
        )
        raise NotImplementedError(msg)
    if not is_mc and is_call is not None and "fx_vol_ann" not in params:
        msg = (
            "closed-form option Greeks require a model exposing fx_vol_ann "
            f"(e.g. GarmanKohlhagenFXModel); {fx_model.model_name} does not"
        )
        raise NotImplementedError(msg)

    std_error: float | None = None
    order = 1 if (is_mc and is_call is not None) else 2
    if is_mc:
        gk_model = typing.cast(GarmanKohlhagenFXModel, fx_model)
        draws = _draw_qmc(n_paths, 1, random_type, seed, scramble, rng)[:, 0]
        std_error = _monte_carlo_fx_std_error(trade, gk_model, draws, is_call)
        price_fn = _monte_carlo_fx_price(trade, draws, is_call)
    elif is_call is None:
        price_fn = _closed_form_forward_price(
            typing.cast(FXForwardTrade, trade), fx_model
        )
    else:
        price_fn = _closed_form_option_price(
            typing.cast(FXEuropeanOptionTrade, trade), fx_model, is_call
        )

    price, grads, hess = _run_forward_ad(price_fn, params, seeds, order)
    opt_type = (
        getattr(trade, "option_type", None) if is_call is not None else None
    )
    return _build_greeks_result(
        price=price,
        grads=grads,
        hess=hess,
        method="monte_carlo" if is_mc else "autodiff",
        model_name=fx_model.model_name,
        params=params,
        seeds=seeds,
        option_type=opt_type,
        std_error=std_error,
    )


def _compute_ir_greeks(
    trade: ForwardRateAgreementTrade | InterestRateSwapTrade | SwaptionTrade,
    model: ModelInput,
    *,
    is_mc: bool,
) -> GreeksResult:
    if not isinstance(model, (InterestRateModel, LGMParams)):
        msg = (
            "IR trade requires an InterestRateModel or LGMParams, got "
            f"{type(model).__name__}"
        )
        raise TypeError(msg)
    ir_model = _get_ir_model(model)
    if is_mc:
        msg = (
            "pathwise (monte_carlo) Greeks are not supported for IR trades; "
            "use method='autodiff'"
        )
        raise NotImplementedError(msg)

    is_swaption = isinstance(trade, SwaptionTrade)
    if is_swaption and not isinstance(ir_model, LGMModel):
        msg = (
            "Swaption Greeks require an LGMModel (or TwoFactorLGM / LGMParams), "
            f"got {type(ir_model).__name__}"
        )
        raise NotImplementedError(msg)

    params = _ir_seed_params(ir_model, is_swaption=is_swaption)
    seeds = tuple(params)
    boundary_fn: typing.Callable[[dict[str, float]], np.ndarray] | None = None
    if isinstance(trade, ForwardRateAgreementTrade):
        price_fn = _closed_form_fra_price(trade, ir_model)
    elif isinstance(trade, InterestRateSwapTrade):
        price_fn = _closed_form_irs_price(trade, ir_model)
    else:
        price_fn, boundary_fn = _lgm_swaption_ad_price(
            trade, typing.cast(LGMModel, ir_model)
        )

    price, grads, hess = _run_forward_ad(
        price_fn, params, seeds, order=2, boundary_hessian_fn=boundary_fn
    )
    return _build_greeks_result(
        price=price,
        grads=grads,
        hess=hess,
        method="autodiff",
        model_name=ir_model.model_name,
        params=params,
        seeds=seeds,
        option_type=None,
        std_error=None,
    )


def _compute_inflation_greeks(
    trade: ZeroCouponInflationSwapTrade | YearOnYearInflationSwapTrade | CPIOptionTrade,
    model: ModelInput,
    *,
    is_mc: bool,
    n_paths: int,
    random_type: RandomSequenceType | str,
    seed: int | None,
    scramble: bool,
    rng: np.random.Generator | None,
) -> GreeksResult:
    if not isinstance(model, InflationModel):
        msg = (
            "Inflation trade requires an InflationModel, got "
            f"{type(model).__name__}"
        )
        raise TypeError(msg)
    if not isinstance(model, (BlackInflationModel, JarrowYildirimModel)):
        msg = (
            f"Unsupported InflationModel {type(model).__name__}; expected "
            "BlackInflationModel or JarrowYildirimModel"
        )
        raise TypeError(msg)

    is_call = (
        _option_is_call(trade.option_type)
        if isinstance(trade, CPIOptionTrade)
        else None
    )
    if is_mc and not isinstance(model, BlackInflationModel):
        msg = (
            "pathwise (monte_carlo) inflation Greeks require "
            f"BlackInflationModel, got {model.model_name}"
        )
        raise NotImplementedError(msg)

    params = _inflation_seed_params(model)
    seeds = tuple(params)
    std_error: float | None = None
    order = 1 if (is_mc and is_call is not None) else 2

    if is_mc:
        black_model = typing.cast(BlackInflationModel, model)
        dim = (
            len(np.asarray(trade.payment_times_yrs))
            if isinstance(trade, YearOnYearInflationSwapTrade)
            else 1
        )
        draws = _draw_qmc(n_paths, dim, random_type, seed, scramble, rng)
        price_fn, std_error = _monte_carlo_inflation_price(
            trade, black_model, draws, is_call
        )
    elif isinstance(trade, ZeroCouponInflationSwapTrade):
        price_fn = _closed_form_zcis_price(trade, model)
    elif isinstance(trade, YearOnYearInflationSwapTrade):
        price_fn = _closed_form_yoy_price(trade, model)
    else:
        assert is_call is not None
        price_fn = _closed_form_cpi_option_price(trade, model, is_call)

    price, grads, hess = _run_forward_ad(price_fn, params, seeds, order)
    opt_type = (
        getattr(trade, "option_type", None) if is_call is not None else None
    )
    return _build_greeks_result(
        price=price,
        grads=grads,
        hess=hess,
        method="monte_carlo" if is_mc else "autodiff",
        model_name=model.model_name,
        params=params,
        seeds=seeds,
        option_type=opt_type,
        std_error=std_error,
    )


def _build_greeks_result(
    *,
    price: float,
    grads: dict[str, float],
    hess: dict[str, dict[str, float]] | None,
    method: str,
    model_name: str,
    params: dict[str, float],
    seeds: tuple[str, ...],
    option_type: OptionType | str | None,
    std_error: float | None,
) -> GreeksResult:
    """Assemble the canonical ``GreeksResult`` dictionary."""
    gamma = (
        hess["spot_fx"]["spot_fx"]
        if (hess is not None and "spot_fx" in hess)
        else None
    )
    vega = (
        grads["fx_vol_ann"]
        if "fx_vol_ann" in grads
        else grads["cpi_vol_ann"]
        if "cpi_vol_ann" in grads
        else grads.get("vol_shift_ann")
    )
    vanna = (
        hess["spot_fx"]["fx_vol_ann"]
        if (hess is not None and "spot_fx" in hess and "fx_vol_ann" in hess)
        else None
    )
    volga: float | None = None
    if hess is not None:
        for vol_key in ("fx_vol_ann", "cpi_vol_ann", "vol_shift_ann"):
            if vol_key in hess:
                volga = hess[vol_key][vol_key]
                break
    convexity = (
        hess["rate_shift_ann"]["rate_shift_ann"]
        if (hess is not None and "rate_shift_ann" in hess)
        else None
    )

    res: dict[str, Any] = {
        "price": price,
        "delta": grads.get("spot_fx"),
        "gamma": gamma,
        "vega": vega,
        "vanna": vanna,
        "volga": volga,
        "rho_domestic": grads.get("domestic_rate_ann"),
        "rho_foreign": grads.get("foreign_rate_ann"),
        "rho": grads.get("rate_shift_ann"),
        "convexity": convexity,
        "rho_nominal": grads.get("nominal_rate_shift_ann"),
        "rho_real": grads.get("real_rate_shift_ann"),
        "sensitivities": dict(grads),
        "hessian": hess,
        "method": method,
        "model_name": model_name,
        "parameters": dict(params),
        "available_parameters": list(seeds),
        "option_type": option_type,
    }
    if std_error is not None:
        res["std_error"] = std_error
    return GreeksResult(res)


def compute_greeks(
    trade: TradeInput,
    model: ModelInput,
    *,
    method: str = "autodiff",
    n_paths: int = 10_000,
    random_type: RandomSequenceType | str = RandomSequenceType.SOBOL,
    seed: int | None = 42,
    scramble: bool = True,
    rng: np.random.Generator | None = None,
) -> GreeksResult:
    r"""Compute derivative Greeks by forward-mode automatic differentiation.

    Supports FX (:class:`FXForwardTrade`, :class:`FXEuropeanOptionTrade`),
    Interest Rate (:class:`ForwardRateAgreementTrade`,
    :class:`InterestRateSwapTrade`, :class:`SwaptionTrade`), and Inflation
    (:class:`ZeroCouponInflationSwapTrade`,
    :class:`YearOnYearInflationSwapTrade`, :class:`CPIOptionTrade`) trades.

    Two :meth:`method` strategies are provided:

    - ``"autodiff"`` (alias ``"closed_form"``): differentiates the analytical
      closed-form / exact quadrature pricer through forward-mode dual numbers,
      populating first-order ``sensitivities`` and the full symmetric second-order
      ``hessian`` matrix (including diagonal higher-order terms such as ``volga``
      / ``convexity`` and off-diagonal cross-gammas such as ``vanna``).
    - ``"monte_carlo"``: differentiates a pathwise Monte Carlo payoff evaluated
      on frozen quasi-random draws (supported for :class:`GarmanKohlhagenFXModel`
      FX trades and :class:`BlackInflationModel` inflation trades). For
      piecewise-affine option payoffs (``FXEuropeanOptionTrade`` and
      ``CPIOptionTrade``), ``order=1`` is used so ``hessian`` and ``gamma`` are
      ``None``.

    Args:
        trade: A supported FX, IR, or inflation trade descriptor.
        model: Compatible stochastic model (or :class:`LGMParams` for IR).
        method: ``"autodiff"`` / ``"closed_form"`` or ``"monte_carlo"``.
        n_paths: Number of simulation paths for ``"monte_carlo"``.
        random_type: QMC / PRNG sequence type for path generation.
        seed: Random seed for reproducible draws.
        scramble: Owen scrambling for Sobol/Halton sequences.
        rng: Optional pre-configured NumPy generator.

    Returns:
        A :class:`GreeksResult` mapping containing ``price``, first-order
        sensitivities (``delta``, ``vega``, ``rho*``, ``sensitivities``),
        second-order sensitivities (``gamma``, ``vanna``, ``volga``,
        ``convexity``, full ``hessian``), ``method``, ``model_name``,
        ``parameters``, and ``available_parameters``.

    Raises:
        ValueError: On an unknown method or missing sensitivity seed.
        TypeError: On an unsupported or mismatched trade/model pair.
        NotImplementedError: On unsupported analytical/MC model combinations.
    """
    method_l = method.strip().lower()
    if method_l not in {"autodiff", "closed_form", "monte_carlo"}:
        msg = (
            f"unknown Greeks method {method!r}; expected 'autodiff' or 'monte_carlo'"
        )
        raise ValueError(msg)
    is_mc = method_l == "monte_carlo"

    if isinstance(trade, (FXForwardTrade, FXEuropeanOptionTrade)):
        return _compute_fx_greeks(
            trade,
            model,
            is_mc=is_mc,
            n_paths=n_paths,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
            rng=rng,
        )
    if isinstance(
        trade, (ForwardRateAgreementTrade, InterestRateSwapTrade, SwaptionTrade)
    ):
        return _compute_ir_greeks(trade, model, is_mc=is_mc)
    if isinstance(
        trade,
        (
            ZeroCouponInflationSwapTrade,
            YearOnYearInflationSwapTrade,
            CPIOptionTrade,
        ),
    ):
        return _compute_inflation_greeks(
            trade,
            model,
            is_mc=is_mc,
            n_paths=n_paths,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
            rng=rng,
        )

    msg = f"unsupported trade type {type(trade).__name__}"
    raise TypeError(msg)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


class GreeksResult(dict[str, typing.Any]):
    """Greeks container supporting dict and attribute access.

    Supports:
    - Standard dict indexing: ``res["delta"]``, ``res["hessian"]``
    - Direct attribute access: ``res.delta``, ``res.vanna``, ``res.hessian``
    - ``None`` values for sensitivities not applicable to a trade or model.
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

    def cross_gamma(self, param_a: str, param_b: str) -> float | None:
        """Return second-order partial ``d2V / (d param_a d param_b)``, if computed."""
        hess = self.get("hessian")
        if hess is None or param_a not in hess or param_b not in hess[param_a]:
            return None
        return float(hess[param_a][param_b])

    @property
    def price(self) -> float:
        """The differentiated trade price."""
        return float(self["price"])

    @property
    def delta(self) -> float | None:
        """Sensitivity of the price to ``spot_fx``."""
        val = self.get("delta")
        return float(val) if val is not None else None

    @property
    def gamma(self) -> float | None:
        """Second-order sensitivity of the price to ``spot_fx``."""
        val = self.get("gamma")
        return float(val) if val is not None else None

    @property
    def vega(self) -> float | None:
        """Sensitivity of the price to volatility (FX, CPI, or IR vol shift)."""
        val = self.get("vega")
        return float(val) if val is not None else None

    @property
    def vanna(self) -> float | None:
        """Cross-gamma sensitivity ``d2V / (d spot_fx d fx_vol_ann)``."""
        val = self.get("vanna")
        return float(val) if val is not None else None

    @property
    def volga(self) -> float | None:
        """Second-order volatility sensitivity ``d2V / d sigma^2``."""
        val = self.get("volga")
        return float(val) if val is not None else None

    @property
    def rho_domestic(self) -> float | None:
        """Sensitivity of the price to ``domestic_rate_ann``."""
        val = self.get("rho_domestic")
        return float(val) if val is not None else None

    @property
    def rho_foreign(self) -> float | None:
        """Sensitivity of the price to ``foreign_rate_ann``."""
        val = self.get("rho_foreign")
        return float(val) if val is not None else None

    @property
    def rho(self) -> float | None:
        """Parallel zero-rate shift sensitivity ``dV / d rate_shift_ann``."""
        val = self.get("rho")
        return float(val) if val is not None else None

    @property
    def convexity(self) -> float | None:
        """Second-order parallel zero-rate convexity ``d2V / d rate_shift_ann^2``."""
        val = self.get("convexity")
        return float(val) if val is not None else None

    @property
    def rho_nominal(self) -> float | None:
        """Nominal zero-rate shift sensitivity for inflation trades."""
        val = self.get("rho_nominal")
        return float(val) if val is not None else None

    @property
    def rho_real(self) -> float | None:
        """Real zero-rate shift sensitivity for inflation trades."""
        val = self.get("rho_real")
        return float(val) if val is not None else None
