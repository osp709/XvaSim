"""Portfolio / netting-set exposure layer for the XVA pipeline.

This module connects the modular stochastic models in :mod:`xvasim.models`
with the path-wise XVA aggregation engine in :mod:`xvasim.cva_engine` by:

1. simulating joint market-factor paths once per scenario batch
   (:func:`simulate_market`),
2. valuing each trade along every path at each exposure date
   (:class:`Trade`, :class:`FXForwardTrade`, :class:`FXEuropeanOptionTrade`),
3. aggregating trade marks into a netting set / portfolio
   (:class:`Portfolio`, :func:`compute_portfolio_exposure`), and
4. driving the full XVA ledger (CVA / DVA / FVA / KVA / MVA / COLVA) from the
   simulated exposure (:func:`compute_portfolio_xva`), optionally net of
   CSA collateral (:class:`CSA`).

Trades are valued *conditional on the simulated state at each exposure
date* using model-consistent analytical / semi-analytical pricing: Gaussian
bond prices and Black-76 formulas for constant-vol FX models, and Lewis (2001)
conditional Fourier pricing for Heston stochastic-volatility FX options. Two
market configurations are supported:

- **Stochastic rates** (:class:`~xvasim.models.fx.TwoCurrencyFXModel`):
  conditional domestic/foreign zero-coupon bond prices come from the
  component interest-rate models' :meth:`InterestRateModel.zero_coupon_bond`.
- **Deterministic curves** (:class:`~xvasim.models.fx.GarmanKohlhagenFXModel`,
  :class:`~xvasim.models.fx.HestonFXModel`): the conditional bond is the
  ratio of deterministic discount factors.

Public API
----------
- :class:`Trade` — abstract derivative contract base.
- :class:`FXForwardTrade` — foreign-exchange forward contract.
- :class:`FXEuropeanOptionTrade` — vanilla European FX option.
- :class:`CSA` — Credit Support Annex collateral specification.
- :class:`Portfolio` — netting set aggregating a collection of trades.
- :class:`MarketSimulation` — shared simulated market-factor context.
- :class:`PortfolioExposureResult` — simulated exposure result object.
- :func:`simulate_market` — simulate the market-factor paths once.
- :func:`compute_collateral_balance` — path-wise CSA collateral balance.
- :func:`compute_portfolio_exposure` — value trades and aggregate exposure.
- :func:`simulate_portfolio_exposure` — simulate + value + aggregate.
- :func:`compute_portfolio_xva` — full CVA/DVA/FVA/KVA/MVA/COLVA ledger.

Units & Conventions
-------------------
- Time / tenor in **years** (suffix ``_yrs``).
- Rates / spreads as **annualised decimals** (suffix ``_ann``).
- FX notions are in **foreign currency**; values are in **domestic currency**.
"""

from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.stats import norm

from .cva_engine import compute_exposure_profile, compute_total_xva
from .models.base import FXModel, InflationModel, InterestRateModel
from .models.credit.cir import CIRHazardRateModel
from .models.fx.garman_kohlhagen import GarmanKohlhagenFXModel
from .models.fx.heston import HestonFXModel
from .models.fx.two_currency import TwoCurrencyFXModel
from .models.inflation.black_inflation import BlackInflationModel
from .models.inflation.jarrow_yildirim import (
    InflationSimulationResult,
    JarrowYildirimModel,
)
from .models.ir.hull_white import HullWhite1FModel
from .models.ir.lgm import LGMModel, LGMParams
from .models.ir.vasicek import VasicekModel
from .pricing.common import (
    OptionType,
    _generate_swap_schedule,
    _get_ir_model,
)
from .pricing.inflation import (
    _b_function_kernel,
    _integrated_real_cpi_covariance,
    _integrated_real_rate_variance,
)
from .qmc import RandomSequenceType

__all__ = [
    "CSA",
    "CPIOptionTrade",
    "FXEuropeanOptionTrade",
    "FXForwardTrade",
    "ForwardRateAgreementTrade",
    "InterestRateSwapTrade",
    "MarketSimulation",
    "Portfolio",
    "PortfolioExposureResult",
    "SwaptionTrade",
    "Trade",
    "YearOnYearInflationSwapTrade",
    "ZeroCouponInflationSwapTrade",
    "compute_collateral_balance",
    "compute_portfolio_exposure",
    "compute_portfolio_xva",
    "simulate_market",
    "simulate_portfolio_exposure",
]


# ---------------------------------------------------------------------------
# Trade contracts
# ---------------------------------------------------------------------------


@typing.runtime_checkable
class Trade(typing.Protocol):
    """Structural contract for a derivative contract valued on market paths.

    Any object exposing ``trade_id``, ``notional``, ``maturity_yrs`` and a
    ``value_paths(sim)`` method satisfies this protocol. Concrete trades in
    this module are :class:`FXForwardTrade` and
    :class:`FXEuropeanOptionTrade`; users may implement the same interface
    with custom payoff logic.
    """

    @property
    def trade_id(self) -> str:
        """Unique trade identifier within the portfolio."""
        ...

    @property
    def notional(self) -> float:
        """Notional amount in foreign currency units."""
        ...

    @property
    def maturity_yrs(self) -> float:
        """Maturity in years."""
        ...

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Return the trade's mark-to-market at every exposure date.

        Args:
            sim: Shared simulated market context
                (:class:`MarketSimulation`).

        Returns:
            Array of shape ``(n_paths, n_dates)`` with the trade value in
            domestic currency at each simulation date.
        """
        ...


def _validate_trade_header(trade_id: str, notional: float) -> None:
    """Validate common trade identifier and notional fields."""
    if not trade_id or not isinstance(trade_id, str):
        msg = f"trade_id must be a non-empty string, got {trade_id!r}"
        raise ValueError(msg)
    if not np.isfinite(notional):
        msg = f"notional must be finite, got {notional}"
        raise ValueError(msg)


def _validate_trade(
    trade_id: str,
    notional: float,
    strike_fx: float,
    maturity_yrs: float,
) -> None:
    """Validate common FX trade contract parameters."""
    _validate_trade_header(trade_id, notional)
    if strike_fx <= 0.0:
        msg = f"strike_fx must be strictly positive, got {strike_fx}"
        raise ValueError(msg)
    if maturity_yrs <= 0.0:
        msg = f"maturity_yrs must be strictly positive, got {maturity_yrs}"
        raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class FXForwardTrade:
    """Foreign-exchange forward: pays ``N × (S(T) − K)`` in domestic currency.

    Attributes:
        trade_id: Unique trade identifier within the portfolio.
        notional: Notional amount in foreign currency units.
        strike_fx: Forward strike (domestic per foreign).
        maturity_yrs: Maturity in years.
    """

    trade_id: str
    notional: float
    strike_fx: float
    maturity_yrs: float

    def __post_init__(self) -> None:
        _validate_trade(self.trade_id, self.notional, self.strike_fx, self.maturity_yrs)

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise forward value ``N × (S(t)·P_f(t,T) − K·P_d(t,T))``."""
        return _fx_forward_value_paths(
            sim=sim,
            notional=self.notional,
            strike_fx=self.strike_fx,
            maturity_yrs=self.maturity_yrs,
        )


@dataclasses.dataclass(frozen=True)
class FXEuropeanOptionTrade:
    """Vanilla European FX option on spot.

    The option is valued conditional on the simulated spot (and instantaneous
    variance under :class:`~xvasim.models.fx.HestonFXModel`) at each exposure
    date:

    - Constant-volatility models (:class:`~xvasim.models.fx.TwoCurrencyFXModel`
      and :class:`~xvasim.models.fx.GarmanKohlhagenFXModel`) use Black-76 under
      the conditional forward ``F(t) = S(t)·P_f(t,T)/P_d(t,T)``.
    - Stochastic-volatility :class:`~xvasim.models.fx.HestonFXModel` uses
      conditional Lewis (2001) Fourier pricing given ``(S(t), v(t))``.

    Attributes:
        trade_id: Unique trade identifier within the portfolio.
        notional: Notional amount in foreign currency units.
        strike_fx: Option strike (domestic per foreign).
        maturity_yrs: Option expiry in years.
        option_type: Call or put (:class:`~xvasim.pricing.OptionType`
            or ``"call"`` / ``"put"``).
    """

    trade_id: str
    notional: float
    strike_fx: float
    maturity_yrs: float
    option_type: OptionType | str = OptionType.CALL

    def __post_init__(self) -> None:
        _validate_trade(self.trade_id, self.notional, self.strike_fx, self.maturity_yrs)

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise Black-76 option value at every exposure date."""
        return _fx_option_value_paths(
            sim=sim,
            notional=self.notional,
            strike_fx=self.strike_fx,
            maturity_yrs=self.maturity_yrs,
            option_type=self.option_type,
        )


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

    @property
    def maturity_yrs(self) -> float:
        """Settlement maturity ``end_yrs`` in years."""
        return float(self.end_yrs)

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise FRA value at every exposure date."""
        return _fra_value_paths(
            sim=sim,
            notional=self.notional,
            fixed_rate_ann=self.fixed_rate_ann,
            start_yrs=self.start_yrs,
            end_yrs=self.end_yrs,
            is_payer=self.is_payer,
        )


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

    @property
    def maturity_yrs(self) -> float:
        """Final payment date of the swap in years."""
        pts = (
            list(self.payment_times_yrs)
            if isinstance(self.payment_times_yrs, tuple)
            else self.payment_times_yrs
        )
        pay_times = _generate_swap_schedule(self.tenor_yrs, pts, self.pay_freq_yrs)
        return float(pay_times[-1])

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise IRS mark-to-market at every exposure date."""
        pts = (
            list(self.payment_times_yrs)
            if isinstance(self.payment_times_yrs, tuple)
            else self.payment_times_yrs
        )
        pay_times = _generate_swap_schedule(self.tenor_yrs, pts, self.pay_freq_yrs)
        return _irs_value_paths(
            sim=sim,
            notional=self.notional,
            fixed_rate_ann=self.fixed_rate_ann,
            payment_times_yrs=pay_times,
            spread_ann=self.spread_ann,
            is_payer=self.is_payer,
        )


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

    @property
    def maturity_yrs(self) -> float:
        """Option expiry ``expiry_yrs`` in years."""
        return float(self.expiry_yrs)

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise conditional swaption value at every exposure date."""
        return _swaption_value_paths(
            sim=sim,
            notional=self.notional,
            expiry_yrs=self.expiry_yrs,
            swap_tenor_yrs=self.swap_tenor_yrs,
            fixed_rate_ann=self.fixed_rate_ann,
            pay_freq_yrs=self.pay_freq_yrs,
            is_payer=self.is_payer,
        )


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

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise ZCIS mark-to-market at every exposure date."""
        return _zcis_value_paths(
            sim=sim,
            notional=self.notional,
            strike_rate_ann=self.strike_rate_ann,
            maturity_yrs=self.maturity_yrs,
            is_payer=self.is_payer,
        )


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

    @property
    def maturity_yrs(self) -> float:
        """Final payment date of the YoY swap in years."""
        pay_times = np.sort(np.asarray(self.payment_times_yrs, dtype=np.float64))
        return float(pay_times[-1])

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise YoY inflation swap mark-to-market at every exposure date."""
        return _yoy_value_paths(
            sim=sim,
            notional=self.notional,
            fixed_rate_ann=self.fixed_rate_ann,
            payment_times_yrs=np.sort(
                np.asarray(self.payment_times_yrs, dtype=np.float64)
            ),
            is_payer=self.is_payer,
        )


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

    def value_paths(self, sim: MarketSimulation) -> np.ndarray:
        """Path-wise CPI option value at every exposure date."""
        return _cpi_option_value_paths(
            sim=sim,
            notional=self.notional,
            strike_rate_ann=self.strike_rate_ann,
            maturity_yrs=self.maturity_yrs,
            option_type=self.option_type,
        )


# ---------------------------------------------------------------------------
# Shared market simulation context
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MarketSimulation:
    """Shared simulated market-factor context for a scenario batch.

    Supports single-asset (FX, IR, or Inflation) as well as coupled
    multi-asset scenario batches.

    Attributes:
        times_yrs: 1-D exposure date grid (years), shape ``(n_dates,)``.
        n_paths: Number of Monte Carlo paths.
        fx_model: Optional FX market model that produced the FX paths.
        fx_spot_paths: FX spot paths, shape ``(n_paths, n_dates)`` if simulated.
        domestic_state_paths: Domestic IR state paths from FX simulation,
            shape ``(n_paths, n_dates)`` if simulated.
        foreign_state_paths: Foreign IR state paths from FX simulation,
            shape ``(n_paths, n_dates)`` if simulated.
        domestic_df_paths: Domestic bank-account / deterministic discount
            factors D_d(0, t_j), shape ``(n_paths, n_dates)``.
        foreign_df_paths: Foreign discount factors, shape ``(n_paths, n_dates)``
            if FX simulated.
        fx_variance_paths: Optional Heston instantaneous variance paths ``v(t)``,
            shape ``(n_paths, n_dates)`` when simulated with
            :class:`~xvasim.models.fx.HestonFXModel`.
        ir_model: Optional standalone or domestic IR model.
        ir_state_paths: IR state paths, shape ``(n_paths, n_dates)`` if simulated.
        ir_df_paths: IR discount factors, shape ``(n_paths, n_dates)`` if simulated.
        inflation_model: Optional inflation model.
        cpi_index_paths: Simulated CPI index paths, shape ``(n_paths, n_dates)``
            if simulated.
        real_state_paths: Simulated real-rate state paths (Jarrow-Yildirim),
            shape ``(n_paths, n_dates)`` if simulated.
    """

    times_yrs: np.ndarray
    n_paths: int
    fx_model: FXModel | None = None
    fx_spot_paths: np.ndarray = dataclasses.field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    domestic_state_paths: np.ndarray = dataclasses.field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    foreign_state_paths: np.ndarray = dataclasses.field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    domestic_df_paths: np.ndarray = dataclasses.field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    foreign_df_paths: np.ndarray = dataclasses.field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    fx_variance_paths: np.ndarray | None = None
    ir_model: InterestRateModel | None = None
    ir_state_paths: np.ndarray | None = None
    ir_df_paths: np.ndarray | None = None
    inflation_model: InflationModel | None = None
    cpi_index_paths: np.ndarray | None = None
    real_state_paths: np.ndarray | None = None

    def __post_init__(self) -> None:
        n_dates = self.times_yrs.shape[0]
        if self.fx_spot_paths.size == 0 and self.fx_model is None:
            object.__setattr__(
                self,
                "fx_spot_paths",
                np.zeros((self.n_paths, n_dates), dtype=np.float64),
            )
        if self.domestic_state_paths.size == 0:
            if self.fx_variance_paths is not None:
                object.__setattr__(
                    self, "domestic_state_paths", self.fx_variance_paths
                )
            elif self.fx_model is None:
                dom_states = (
                    self.ir_state_paths
                    if self.ir_state_paths is not None
                    else np.zeros((self.n_paths, n_dates), dtype=np.float64)
                )
                object.__setattr__(self, "domestic_state_paths", dom_states)
        if self.foreign_state_paths.size == 0 and self.fx_model is None:
            object.__setattr__(
                self,
                "foreign_state_paths",
                np.zeros((self.n_paths, n_dates), dtype=np.float64),
            )
        if self.domestic_df_paths.size == 0 and self.fx_model is None:
            dom_dfs = (
                self.ir_df_paths
                if self.ir_df_paths is not None
                else np.ones((self.n_paths, n_dates), dtype=np.float64)
            )
            object.__setattr__(self, "domestic_df_paths", dom_dfs)
        if self.foreign_df_paths.size == 0 and self.fx_model is None:
            object.__setattr__(
                self,
                "foreign_df_paths",
                np.ones((self.n_paths, n_dates), dtype=np.float64),
            )
        for field_name in (
            "fx_spot_paths",
            "domestic_state_paths",
            "foreign_state_paths",
            "domestic_df_paths",
            "foreign_df_paths",
            "fx_variance_paths",
            "ir_state_paths",
            "ir_df_paths",
            "cpi_index_paths",
            "real_state_paths",
        ):
            arr = getattr(self, field_name)
            if arr is not None and arr.shape != (self.n_paths, n_dates):
                msg = (
                    f"{field_name} must have shape ({self.n_paths}, {n_dates}), "
                    f"got {arr.shape}"
                )
                raise ValueError(msg)


def _require_fx_context(
    sim: MarketSimulation,
) -> tuple[FXModel, np.ndarray]:
    """Return the simulated FX model and spot paths or raise ValueError."""
    if sim.fx_model is None:
        msg = "FX trades require an fx_model and fx_spot_paths in MarketSimulation"
        raise ValueError(msg)
    return sim.fx_model, sim.fx_spot_paths


def _conditional_domestic_bond(
    sim: MarketSimulation, col: int, maturity_yrs: float
) -> np.ndarray:
    """Conditional domestic zero-coupon bond price P_d(t_j, T) along paths."""
    fx, _ = _require_fx_context(sim)
    t = float(sim.times_yrs[col])
    if isinstance(fx, TwoCurrencyFXModel) and sim.domestic_state_paths is not None:
        states = sim.domestic_state_paths[:, col]
        return np.asarray(
            fx.domestic_ir_model.zero_coupon_bond(t, maturity_yrs, states),
            dtype=np.float64,
        )
    df_t = float(fx.domestic_discount_factor(t))
    df_mat = float(fx.domestic_discount_factor(maturity_yrs))
    return np.full(sim.n_paths, df_mat / max(df_t, 1e-18))


def _conditional_foreign_bond(
    sim: MarketSimulation, col: int, maturity_yrs: float
) -> np.ndarray:
    """Conditional foreign zero-coupon bond price P_f(t_j, T) along paths."""
    fx, _ = _require_fx_context(sim)
    t = float(sim.times_yrs[col])
    if isinstance(fx, TwoCurrencyFXModel) and sim.foreign_state_paths is not None:
        states = sim.foreign_state_paths[:, col]
        return np.asarray(
            fx.foreign_ir_model.zero_coupon_bond(t, maturity_yrs, states),
            dtype=np.float64,
        )
    df_t = float(fx.foreign_discount_factor(t))
    df_mat = float(fx.foreign_discount_factor(maturity_yrs))
    return np.full(sim.n_paths, df_mat / max(df_t, 1e-18))


def _fx_forward_value_paths(
    sim: MarketSimulation,
    notional: float,
    strike_fx: float,
    maturity_yrs: float,
) -> np.ndarray:
    """Path-wise value of an FX forward at each exposure date."""
    _, spot_paths = _require_fx_context(sim)
    n_dates = sim.times_yrs.shape[0]
    out = np.empty((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        if t >= maturity_yrs:
            if abs(t - maturity_yrs) < 1e-12:
                out[:, j] = notional * (spot_paths[:, j] - strike_fx)
            else:
                out[:, j] = 0.0
            continue
        p_d = _conditional_domestic_bond(sim, j, maturity_yrs)
        p_f = _conditional_foreign_bond(sim, j, maturity_yrs)
        out[:, j] = notional * (spot_paths[:, j] * p_f - strike_fx * p_d)
    return out


def _option_is_call(option_type: typing.Any) -> bool:
    """Resolve an option type to a call/put boolean."""
    if isinstance(option_type, str):
        return option_type.strip().lower() == "call"
    opt_val = getattr(option_type, "value", str(option_type)).lower()
    return opt_val.endswith("call")


def _fx_option_value_paths(
    sim: MarketSimulation,
    notional: float,
    strike_fx: float,
    maturity_yrs: float,
    option_type: typing.Any,
) -> np.ndarray:
    """Path-wise conditional value of a European FX option at each exposure date."""
    fx, spot_paths = _require_fx_context(sim)
    if not isinstance(
        fx, (TwoCurrencyFXModel, GarmanKohlhagenFXModel, HestonFXModel)
    ):
        msg = (
            "FXEuropeanOptionTrade requires TwoCurrencyFXModel, "
            "GarmanKohlhagenFXModel, or HestonFXModel, "
            f"got {fx.__class__.__name__}"
        )
        raise NotImplementedError(msg)

    is_call = _option_is_call(option_type)
    omega = 1.0 if is_call else -1.0
    opt_str = "call" if is_call else "put"
    var_paths = (
        sim.fx_variance_paths
        if sim.fx_variance_paths is not None
        else sim.domestic_state_paths
    )

    n_dates = sim.times_yrs.shape[0]
    out = np.empty((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        if t >= maturity_yrs:
            if abs(t - maturity_yrs) < 1e-12:
                intrinsic = np.maximum(
                    omega * (spot_paths[:, j] - strike_fx), 0.0
                )
                out[:, j] = notional * intrinsic
            else:
                out[:, j] = 0.0
            continue

        p_d = _conditional_domestic_bond(sim, j, maturity_yrs)
        p_f = _conditional_foreign_bond(sim, j, maturity_yrs)
        rem_yrs = maturity_yrs - t

        if isinstance(fx, HestonFXModel):
            out[:, j] = fx.conditional_option_price(
                spot=spot_paths[:, j],
                variance=var_paths[:, j],
                strike=strike_fx,
                remaining_maturity_yrs=rem_yrs,
                option_type=opt_str,
                notional=notional,
                domestic_df=p_d,
                foreign_df=p_f,
            )
            continue

        vol = fx.fx_vol_ann
        fwd = spot_paths[:, j] * p_f / np.maximum(p_d, 1e-18)
        vol_sqrt = vol * np.sqrt(rem_yrs)
        if vol_sqrt < 1e-12:
            intrinsic = np.maximum(omega * (fwd - strike_fx), 0.0)
            out[:, j] = notional * p_d * intrinsic
            continue

        d1 = (np.log(fwd / max(strike_fx, 1e-18)) + 0.5 * vol**2 * rem_yrs) / vol_sqrt
        d2 = d1 - vol_sqrt
        black_price = omega * (
            fwd * norm.cdf(omega * d1) - strike_fx * norm.cdf(omega * d2)
        )
        out[:, j] = notional * p_d * black_price
    return out


# ---------------------------------------------------------------------------
# IR & Inflation conditional valuation helpers
# ---------------------------------------------------------------------------


def _require_ir_context(
    sim: MarketSimulation,
) -> tuple[InterestRateModel, np.ndarray]:
    """Resolve the active InterestRateModel and its state paths."""
    if sim.ir_model is not None and sim.ir_state_paths is not None:
        return sim.ir_model, sim.ir_state_paths
    if isinstance(sim.fx_model, TwoCurrencyFXModel) and (
        sim.domestic_state_paths is not None
    ):
        return sim.fx_model.domestic_ir_model, sim.domestic_state_paths
    if isinstance(sim.inflation_model, JarrowYildirimModel) and (
        sim.ir_state_paths is not None
    ):
        return sim.inflation_model.nominal_ir_model, sim.ir_state_paths
    msg = (
        "IR trades require an ir_model (or TwoCurrencyFXModel / "
        "JarrowYildirimModel) in MarketSimulation"
    )
    raise ValueError(msg)


def _require_inflation_context(
    sim: MarketSimulation,
) -> tuple[InflationModel, np.ndarray]:
    """Resolve the active InflationModel and its CPI index paths."""
    if sim.inflation_model is None or sim.cpi_index_paths is None:
        msg = (
            "Inflation trades require an inflation_model and cpi_index_paths "
            "in MarketSimulation"
        )
        raise ValueError(msg)
    return sim.inflation_model, sim.cpi_index_paths


def _fixed_period_rate(
    sim: MarketSimulation,
    ir_model: InterestRateModel,
    ir_states: np.ndarray,
    start_yrs: float,
    end_yrs: float,
    current_col: int,
) -> np.ndarray:
    """Realized simple forward/Libor rate for period [start_yrs, end_yrs]."""
    tau = end_yrs - start_yrs
    if start_yrs <= 1e-12:
        df_end = float(ir_model.interpolate_discount_factor(end_yrs))
        return np.full(
            sim.n_paths,
            (1.0 / max(df_end, 1e-18) - 1.0) / tau,
            dtype=np.float64,
        )
    idx_fix = int(np.searchsorted(sim.times_yrs, start_yrs + 1e-12, side="right")) - 1
    idx_fix = max(0, min(idx_fix, current_col))
    t_fix = float(sim.times_yrs[idx_fix])
    x_fix = ir_states[:, idx_fix]
    if abs(t_fix - start_yrs) < 1e-12:
        p_start = np.ones(sim.n_paths, dtype=np.float64)
    else:
        p_start = np.asarray(
            ir_model.zero_coupon_bond(t_fix, start_yrs, x_fix),
            dtype=np.float64,
        )
    p_end = np.asarray(
        ir_model.zero_coupon_bond(t_fix, end_yrs, x_fix),
        dtype=np.float64,
    )
    return (p_start / np.maximum(p_end, 1e-18) - 1.0) / tau


def _fra_value_paths(
    sim: MarketSimulation,
    notional: float,
    fixed_rate_ann: float,
    start_yrs: float,
    end_yrs: float,
    is_payer: bool,
) -> np.ndarray:
    """Path-wise mark-to-market of a Forward Rate Agreement (FRA)."""
    ir_model, ir_states = _require_ir_context(sim)
    sign = 1.0 if is_payer else -1.0
    tau = end_yrs - start_yrs
    n_dates = sim.times_yrs.shape[0]
    out = np.empty((sim.n_paths, n_dates), dtype=np.float64)

    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        if t > end_yrs + 1e-12:
            out[:, j] = 0.0
            continue
        if t < start_yrs - 1e-12:
            x_t = ir_states[:, j]
            p_1 = np.asarray(
                ir_model.zero_coupon_bond(t, start_yrs, x_t), dtype=np.float64
            )
            p_2 = np.asarray(
                ir_model.zero_coupon_bond(t, end_yrs, x_t), dtype=np.float64
            )
            out[:, j] = sign * notional * (p_1 - (1.0 + fixed_rate_ann * tau) * p_2)
            continue

        l_fix = _fixed_period_rate(sim, ir_model, ir_states, start_yrs, end_yrs, j)
        if abs(t - end_yrs) < 1e-12:
            p_2 = np.ones(sim.n_paths, dtype=np.float64)
        else:
            p_2 = np.asarray(
                ir_model.zero_coupon_bond(t, end_yrs, ir_states[:, j]),
                dtype=np.float64,
            )
        out[:, j] = sign * notional * tau * (l_fix - fixed_rate_ann) * p_2
    return out


def _irs_value_paths(
    sim: MarketSimulation,
    notional: float,
    fixed_rate_ann: float,
    payment_times_yrs: np.ndarray,
    spread_ann: float,
    is_payer: bool,
) -> np.ndarray:
    """Path-wise mark-to-market of a vanilla Interest Rate Swap (IRS)."""
    ir_model, ir_states = _require_ir_context(sim)
    sign = 1.0 if is_payer else -1.0
    t_ends = np.asarray(payment_times_yrs, dtype=np.float64)
    t_starts = np.insert(t_ends[:-1], 0, 0.0)
    tau_vec = t_ends - t_starts
    n_periods = len(t_ends)

    n_dates = sim.times_yrs.shape[0]
    out = np.zeros((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        x_t = ir_states[:, j]
        acc = np.zeros(sim.n_paths, dtype=np.float64)
        for k in range(n_periods):
            t_s = float(t_starts[k])
            t_e = float(t_ends[k])
            tau = float(tau_vec[k])
            if t > t_e + 1e-12:
                continue
            if t < t_s - 1e-12:
                p_s = np.asarray(
                    ir_model.zero_coupon_bond(t, t_s, x_t), dtype=np.float64
                )
                p_e = np.asarray(
                    ir_model.zero_coupon_bond(t, t_e, x_t), dtype=np.float64
                )
                acc += p_s - p_e + (spread_ann - fixed_rate_ann) * tau * p_e
            else:
                l_fix = _fixed_period_rate(sim, ir_model, ir_states, t_s, t_e, j)
                if abs(t - t_e) < 1e-12:
                    p_e = np.ones(sim.n_paths, dtype=np.float64)
                else:
                    p_e = np.asarray(
                        ir_model.zero_coupon_bond(t, t_e, x_t), dtype=np.float64
                    )
                acc += tau * (l_fix + spread_ann - fixed_rate_ann) * p_e
        out[:, j] = sign * notional * acc
    return out


def _swaption_value_paths(
    sim: MarketSimulation,
    notional: float,
    expiry_yrs: float,
    swap_tenor_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float,
    is_payer: bool,
) -> np.ndarray:
    """Path-wise conditional European swaption value at each exposure date."""
    ir_model, ir_states = _require_ir_context(sim)
    if not isinstance(ir_model, (LGMModel, HullWhite1FModel, VasicekModel)):
        msg = (
            "SwaptionTrade portfolio valuation requires LGMModel, TwoFactorLGM, "
            f"HullWhite1FModel, or VasicekModel, got {type(ir_model).__name__}"
        )
        raise NotImplementedError(msg)

    sign = 1.0 if is_payer else -1.0
    n_periods = max(1, round(swap_tenor_yrs / pay_freq_yrs))
    actual_freq = swap_tenor_yrs / n_periods
    payment_times = np.array(
        [expiry_yrs + actual_freq * (k + 1) for k in range(n_periods)],
        dtype=np.float64,
    )

    gh_nodes, gh_weights = leggauss(32)

    def _lgm_swap_val(x_arr: np.ndarray) -> np.ndarray:
        p_tks = np.stack(
            [
                np.asarray(
                    ir_model.zero_coupon_bond(expiry_yrs, float(tk), x_arr),
                    dtype=np.float64,
                )
                for tk in payment_times
            ],
            axis=1,
        )
        ann_x = actual_freq * np.sum(p_tks, axis=1)
        val_x = (1.0 - p_tks[:, -1]) - fixed_rate_ann * ann_x
        return val_x if is_payer else -val_x

    lgm_x_star = float("nan")
    if isinstance(ir_model, LGMModel) and expiry_yrs > 0.0:
        sig_exp = math.sqrt(max(ir_model.zeta(expiry_yrs), 1e-12))
        grid = np.linspace(-20.0 * sig_exp, 20.0 * sig_exp, 801)
        vals = _lgm_swap_val(grid)
        changes = np.where(np.diff(np.sign(vals)) != 0)[0]
        if changes.size > 0:
            i0 = int(changes[0])
            lgm_x_star = float(
                brentq(
                    lambda xv: float(_lgm_swap_val(np.array([xv]))[0]),
                    float(grid[i0]),
                    float(grid[i0 + 1]),
                    xtol=1e-13,
                )
            )

    n_dates = sim.times_yrs.shape[0]
    out = np.empty((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        if t > expiry_yrs + 1e-12:
            out[:, j] = 0.0
            continue

        x_t = ir_states[:, j]
        if abs(t - expiry_yrs) < 1e-12:
            p_mat = np.stack(
                [
                    np.asarray(
                        ir_model.zero_coupon_bond(expiry_yrs, float(tk), x_t),
                        dtype=np.float64,
                    )
                    for tk in payment_times
                ],
                axis=1,
            )
            ann = actual_freq * np.sum(p_mat, axis=1)
            swap_v = (1.0 - p_mat[:, -1]) - fixed_rate_ann * ann
            out[:, j] = notional * np.maximum(sign * swap_v, 0.0)
            continue

        p_t_exp = np.asarray(
            ir_model.zero_coupon_bond(t, expiry_yrs, x_t), dtype=np.float64
        )
        if isinstance(ir_model, LGMModel):
            h_exp = float(ir_model.h_function(expiry_yrs))
            delta_zeta = max(ir_model.zeta(expiry_yrs) - ir_model.zeta(t), 0.0)
            x_mean = x_t - h_exp * delta_zeta
            cond_std = math.sqrt(delta_zeta)
            if cond_std < 1e-14:
                pay_0 = np.maximum(_lgm_swap_val(x_mean), 0.0)
                out[:, j] = notional * p_t_exp * pay_0
                continue

            if np.isfinite(lgm_x_star):
                z_star = np.clip((lgm_x_star - x_mean) / cond_std, -10.0, 10.0)
                z_lo = z_star if is_payer else np.full_like(z_star, -10.0)
                z_hi = np.full_like(z_star, 10.0) if is_payer else z_star
            else:
                itm = float(_lgm_swap_val(np.array([0.0]))[0]) > 0.0
                if not itm:
                    out[:, j] = 0.0
                    continue
                z_lo = np.full(sim.n_paths, -10.0, dtype=np.float64)
                z_hi = np.full(sim.n_paths, 10.0, dtype=np.float64)

            z_mid = 0.5 * (z_lo + z_hi)
            z_half = 0.5 * (z_hi - z_lo)
            z_pts = (
                z_mid[:, np.newaxis]
                + z_half[:, np.newaxis] * gh_nodes[np.newaxis, :]
            )
            x_exp = x_mean[:, np.newaxis] + cond_std * z_pts
            ann = np.zeros_like(x_exp)
            p_last = np.zeros_like(x_exp)
            for idx_k, tk in enumerate(payment_times):
                p_tk = np.asarray(
                    ir_model.zero_coupon_bond(expiry_yrs, float(tk), x_exp),
                    dtype=np.float64,
                )
                ann += actual_freq * p_tk
                if idx_k == n_periods - 1:
                    p_last = p_tk
            swap_v = sign * ((1.0 - p_last) - fixed_rate_ann * ann)
            payoff = np.maximum(swap_v, 0.0) * norm.pdf(z_pts)
            integral = z_half * (payoff @ gh_weights)
            out[:, j] = notional * p_t_exp * integral
        else:
            p_mat = np.stack(
                [
                    np.asarray(
                        ir_model.zero_coupon_bond(t, float(tk), x_t),
                        dtype=np.float64,
                    )
                    for tk in payment_times
                ],
                axis=1,
            )
            ann = actual_freq * np.sum(p_mat, axis=1)
            fwd_swap = (p_t_exp - p_mat[:, -1]) / np.maximum(ann, 1e-18)
            kappa = (
                ir_model.a_ann
                if isinstance(ir_model, HullWhite1FModel)
                else ir_model.kappa_ann
            )
            sigma = ir_model.sigma_ann
            delta = expiry_yrs - t
            var_r = (
                (sigma * sigma / (2.0 * kappa)) * (1.0 - math.exp(-2.0 * kappa * delta))
                if abs(kappa) > 1e-10
                else sigma * sigma * delta
            )
            b_vals = np.array(
                [
                    _b_function_kernel(kappa, expiry_yrs, float(tk))
                    for tk in payment_times
                ],
                dtype=np.float64,
            )
            sens = (
                b_vals[-1] * p_mat[:, -1]
                + fixed_rate_ann * (p_mat @ (actual_freq * b_vals))
            ) / np.maximum(ann, 1e-18)
            std_s = math.sqrt(max(var_r, 0.0)) * np.abs(sens)
            diff = sign * (fwd_swap - fixed_rate_ann)
            safe_std = np.maximum(std_s, 1e-14)
            normal_p = np.where(
                std_s > 1e-14,
                diff * norm.cdf(diff / safe_std) + std_s * norm.pdf(diff / safe_std),
                np.maximum(diff, 0.0),
            )
            out[:, j] = notional * ann * normal_p
    return out


def _conditional_nominal_bond(
    sim: MarketSimulation, col: int, maturity_yrs: float
) -> np.ndarray:
    """Conditional nominal zero-coupon bond P_n(t_j, T) for inflation trades."""
    inf, _ = _require_inflation_context(sim)
    t = float(sim.times_yrs[col])
    if t >= maturity_yrs - 1e-12:
        return np.ones(sim.n_paths, dtype=np.float64)
    if isinstance(inf, JarrowYildirimModel):
        states = (
            sim.ir_state_paths[:, col]
            if sim.ir_state_paths is not None
            else np.zeros(sim.n_paths, dtype=np.float64)
        )
        return np.asarray(
            inf.nominal_ir_model.zero_coupon_bond(t, maturity_yrs, states),
            dtype=np.float64,
        )
    if isinstance(inf, BlackInflationModel):
        df_t = float(inf.interpolate_nominal_df(t))
        df_m = float(inf.interpolate_nominal_df(maturity_yrs))
        return np.full(sim.n_paths, df_m / max(df_t, 1e-18), dtype=np.float64)
    msg = f"Unsupported InflationModel {type(inf).__name__}"
    raise TypeError(msg)


def _conditional_real_bond(
    sim: MarketSimulation, col: int, maturity_yrs: float
) -> np.ndarray:
    """Conditional real zero-coupon bond P_r(t_j, T) for inflation trades."""
    inf, _ = _require_inflation_context(sim)
    t = float(sim.times_yrs[col])
    if t >= maturity_yrs - 1e-12:
        return np.ones(sim.n_paths, dtype=np.float64)
    if isinstance(inf, JarrowYildirimModel):
        states = (
            sim.real_state_paths[:, col]
            if sim.real_state_paths is not None
            else np.zeros(sim.n_paths, dtype=np.float64)
        )
        return np.asarray(
            inf.real_ir_model.zero_coupon_bond(t, maturity_yrs, states),
            dtype=np.float64,
        )
    if isinstance(inf, BlackInflationModel):
        df_t = float(inf.interpolate_real_df(t))
        df_m = float(inf.interpolate_real_df(maturity_yrs))
        return np.full(sim.n_paths, df_m / max(df_t, 1e-18), dtype=np.float64)
    msg = f"Unsupported InflationModel {type(inf).__name__}"
    raise TypeError(msg)


def _observed_cpi_at(
    sim: MarketSimulation,
    inf_model: InflationModel,
    cpi_paths: np.ndarray,
    target_yrs: float,
    current_col: int,
) -> np.ndarray:
    """Return observed CPI index at target_yrs <= times_yrs[current_col]."""
    if target_yrs <= 1e-12:
        return np.full(sim.n_paths, inf_model.base_cpi, dtype=np.float64)
    prefix = sim.times_yrs[: current_col + 1]
    idx = int(np.argmin(np.abs(prefix - target_yrs)))
    if abs(float(prefix[idx]) - target_yrs) < 1e-12:
        return cpi_paths[:, idx]
    idx_lo = int(np.searchsorted(prefix, target_yrs, side="right")) - 1
    idx_lo = max(0, min(idx_lo, current_col))
    if idx_lo < current_col:
        t_lo = float(prefix[idx_lo])
        t_hi = float(prefix[idx_lo + 1])
        w = (target_yrs - t_lo) / max(t_hi - t_lo, 1e-18)
        log_lo = np.log(np.maximum(cpi_paths[:, idx_lo], 1e-18))
        log_hi = np.log(np.maximum(cpi_paths[:, idx_lo + 1], 1e-18))
        return np.exp((1.0 - w) * log_lo + w * log_hi)
    return cpi_paths[:, idx_lo]


def _zcis_value_paths(
    sim: MarketSimulation,
    notional: float,
    strike_rate_ann: float,
    maturity_yrs: float,
    is_payer: bool,
) -> np.ndarray:
    """Path-wise mark-to-market of a Zero-Coupon Inflation Swap (ZCIS)."""
    inf, cpi_paths = _require_inflation_context(sim)
    sign = 1.0 if is_payer else -1.0
    k_comp = (1.0 + strike_rate_ann) ** maturity_yrs
    base_cpi = inf.base_cpi

    n_dates = sim.times_yrs.shape[0]
    out = np.empty((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        if t > maturity_yrs + 1e-12:
            out[:, j] = 0.0
            continue
        cpi_ratio = cpi_paths[:, j] / base_cpi
        if abs(t - maturity_yrs) < 1e-12:
            out[:, j] = sign * notional * (cpi_ratio - k_comp)
            continue
        p_n = _conditional_nominal_bond(sim, j, maturity_yrs)
        p_r = _conditional_real_bond(sim, j, maturity_yrs)
        out[:, j] = sign * notional * (cpi_ratio * p_r - k_comp * p_n)
    return out


def _yoy_value_paths(
    sim: MarketSimulation,
    notional: float,
    fixed_rate_ann: float,
    payment_times_yrs: np.ndarray,
    is_payer: bool,
) -> np.ndarray:
    """Path-wise mark-to-market of a Year-on-Year Inflation Swap (YoY)."""
    inf, cpi_paths = _require_inflation_context(sim)
    sign = 1.0 if is_payer else -1.0
    t_ends = np.sort(np.asarray(payment_times_yrs, dtype=np.float64))
    t_starts = np.insert(t_ends[:-1], 0, 0.0)
    n_periods = len(t_ends)

    is_jy = isinstance(inf, JarrowYildirimModel)
    has_jy_gauss = False
    if is_jy:
        assert isinstance(inf, JarrowYildirimModel)
        has_jy_gauss = isinstance(inf.real_ir_model, (LGMModel, HullWhite1FModel))

    n_dates = sim.times_yrs.shape[0]
    out = np.zeros((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        acc = np.zeros(sim.n_paths, dtype=np.float64)
        for k in range(n_periods):
            t_s = float(t_starts[k])
            t_e = float(t_ends[k])
            d_period = t_e - t_s
            if t > t_e + 1e-12:
                continue
            if abs(t - t_e) < 1e-12:
                cpi_s = _observed_cpi_at(sim, inf, cpi_paths, t_s, j)
                acc += (cpi_paths[:, j] / np.maximum(cpi_s, 1e-18) - 1.0) - (
                    fixed_rate_ann * d_period
                )
            elif t > 1e-12 and t >= t_s - 1e-12:
                cpi_s = _observed_cpi_at(sim, inf, cpi_paths, t_s, j)
                p_n = _conditional_nominal_bond(sim, j, t_e)
                p_r = _conditional_real_bond(sim, j, t_e)
                acc += (cpi_paths[:, j] / np.maximum(cpi_s, 1e-18)) * p_r - (
                    1.0 + fixed_rate_ann * d_period
                ) * p_n
            else:
                p_n_s = _conditional_nominal_bond(sim, j, t_s)
                p_r_s = _conditional_real_bond(sim, j, t_s)
                p_n_e = _conditional_nominal_bond(sim, j, t_e)
                p_r_e = _conditional_real_bond(sim, j, t_e)
                naive_ret = (p_r_e / np.maximum(p_n_e, 1e-18)) / np.maximum(
                    p_r_s / np.maximum(p_n_s, 1e-18), 1e-18
                )
                if has_jy_gauss:
                    assert isinstance(inf, JarrowYildirimModel)
                    lam_end = _integrated_real_rate_variance(
                        inf.real_ir_model, t, t_e, t_e
                    )
                    lam_start = _integrated_real_rate_variance(
                        inf.real_ir_model, t, t_s, t_s
                    )
                    var_cond = _integrated_real_rate_variance(
                        inf.real_ir_model, t_s, t_e, t_e
                    )
                    cov_ri = _integrated_real_cpi_covariance(inf, t_s, t_e, t_e)
                    adj = math.exp(
                        -0.5 * lam_end + 0.5 * lam_start + 0.5 * var_cond - cov_ri
                    )
                    adj_ret = naive_ret * adj
                else:
                    adj_ret = naive_ret
                acc += p_n_e * ((adj_ret - 1.0) - fixed_rate_ann * d_period)
        out[:, j] = sign * notional * acc
    return out


def _cpi_option_value_paths(
    sim: MarketSimulation,
    notional: float,
    strike_rate_ann: float,
    maturity_yrs: float,
    option_type: typing.Any,
) -> np.ndarray:
    """Path-wise mark-to-market of a European Zero-Coupon CPI Option."""
    inf, cpi_paths = _require_inflation_context(sim)
    is_call = _option_is_call(option_type)
    omega = 1.0 if is_call else -1.0
    k_comp = (1.0 + strike_rate_ann) ** maturity_yrs
    base_cpi = inf.base_cpi

    n_dates = sim.times_yrs.shape[0]
    out = np.empty((sim.n_paths, n_dates), dtype=np.float64)
    for j in range(n_dates):
        t = float(sim.times_yrs[j])
        if t > maturity_yrs + 1e-12:
            out[:, j] = 0.0
            continue
        cpi_ratio = cpi_paths[:, j] / base_cpi
        if abs(t - maturity_yrs) < 1e-12:
            out[:, j] = notional * np.maximum(omega * (cpi_ratio - k_comp), 0.0)
            continue

        p_n = _conditional_nominal_bond(sim, j, maturity_yrs)
        p_r = _conditional_real_bond(sim, j, maturity_yrs)
        fwd_ratio = cpi_ratio * (p_r / np.maximum(p_n, 1e-18))

        rem_yrs = maturity_yrs - t
        if isinstance(inf, JarrowYildirimModel):
            tot_var = inf.total_variance_at(rem_yrs)
        elif isinstance(inf, BlackInflationModel):
            tot_var = (inf.cpi_vol_ann**2) * rem_yrs
        else:
            tot_var = 0.0

        total_std = math.sqrt(max(tot_var, 0.0))
        if total_std < 1e-12:
            intrinsic = np.maximum(omega * (fwd_ratio - k_comp), 0.0)
            out[:, j] = notional * p_n * intrinsic
            continue

        d1 = (
            np.log(np.maximum(fwd_ratio, 1e-18) / max(k_comp, 1e-18)) + 0.5 * tot_var
        ) / total_std
        d2 = d1 - total_std
        black_p = omega * (
            fwd_ratio * norm.cdf(omega * d1) - k_comp * norm.cdf(omega * d2)
        )
        out[:, j] = notional * p_n * black_p
    return out


# ---------------------------------------------------------------------------
# CSA collateral
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CSA:
    """Credit Support Annex (CSA) collateral specification.

    Models the bilateral collateral agreement that reduces credit exposure
    and generates COLVA. Collateral is valued against the **net** portfolio
    mark (a netting-set concept). The path-wise collateral balance is::

        received = independent_amount + max(net_mtm - threshold_recv, 0)
        posted   = max(-net_mtm - threshold_post, 0)
        balance  = received - posted
        balance  = 0  where |balance| < mta

    where ``balance > 0`` means the firm **holds** collateral received from
    the counterparty and ``balance < 0`` means the firm has **posted** it.

    Extended collateral modelling:

    - **Rehypothecation**: collateral balances held by the firm may be
      reinvested in its investment book at ``reinvestment_rate_ann``
      (annualised). When this rate is positive it supersedes the collateral
      remuneration rate for the funding-remuneration (COLVA) leg; when it is
      zero the remuneration rate applies directly.
    - **Initial margin segregation**: when ``im_segregated`` is True, posted
      initial margin is segregated (held by the central counterparty) and is
      excluded from CSA collateral netting; the segregated amount is instead
      carried by the initial-margin funding stack (MVA).

    Attributes:
        threshold_recv: Threshold (in domestic currency) the counterparty's
            exposure to the firm must exceed before it posts collateral.
        threshold_post: Threshold the firm's exposure to the counterparty must
            exceed before the firm posts collateral.
        mta: Minimum transfer amount — collateral calls below this magnitude
            are not transferred (dead-band applied to the net balance).
        independent_amount: Upfront independent amount held by the firm.
        reinvestment_rate_ann: Annualised reinvestment rate for collateral
            balances in the firm's investment book (rehypothecation). Default
            0.0 disables reinvestment modelling.
        im_segregated: Whether initial margin posted against the CSA is
            segregated (held by the central counterparty) rather than netted
            through the collateral balance. Default False.
    """

    threshold_recv: float = 0.0
    threshold_post: float = 0.0
    mta: float = 0.0
    independent_amount: float = 0.0
    reinvestment_rate_ann: float = 0.0
    im_segregated: bool = False

    def __post_init__(self) -> None:
        for name in (
            "threshold_recv",
            "threshold_post",
            "mta",
            "independent_amount",
            "reinvestment_rate_ann",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                msg = f"{name} must be finite and non-negative, got {value}"
                raise ValueError(msg)


def compute_collateral_balance(net_mtm: np.ndarray, csa: CSA) -> np.ndarray:
    """Compute the path-wise CSA collateral balance from the net portfolio mark.

    Args:
        net_mtm: Signed net portfolio mark, shape ``(n_paths, n_dates)``.
        csa: Collateral agreement specification (:class:`CSA`).

    Returns:
        Signed collateral balance, shape ``(n_paths, n_dates)``; positive when
        the firm holds collateral received from the counterparty.
    """
    mtm = np.asarray(net_mtm, dtype=np.float64)
    received = csa.independent_amount + np.maximum(mtm - csa.threshold_recv, 0.0)
    posted = np.maximum(-mtm - csa.threshold_post, 0.0)
    balance = received - posted
    if csa.mta > 0.0:
        balance = np.where(np.abs(balance) >= csa.mta, balance, 0.0)
    return np.asarray(balance, dtype=np.float64)


# ---------------------------------------------------------------------------
# Portfolio & netting set
# ---------------------------------------------------------------------------


class Portfolio:
    """A portfolio of trades aggregated as a single netting set.

    Args:
        portfolio_id: Optional identifier for the portfolio / netting set.
        trades: Sequence of :class:`Trade` instances to aggregate.
        netting: If True (default), exposure is the positive part of the
            net portfolio mark (trades offset one another). If False, each
            trade's positive exposure is summed without offsetting.
        csa: Optional Credit Support Annex (:class:`CSA`) collateral
            specification. When provided, exposure is net of collateral and
            COLVA is computed in :func:`compute_portfolio_xva`.

    Raises:
        ValueError: If trade identifiers are duplicated.
    """

    def __init__(
        self,
        portfolio_id: str = "portfolio_0",
        trades: typing.Sequence[Trade] = (),
        netting: bool = True,
        csa: CSA | None = None,
    ) -> None:
        if not portfolio_id or not isinstance(portfolio_id, str):
            msg = f"portfolio_id must be a non-empty string, got {portfolio_id!r}"
            raise ValueError(msg)
        trade_list = list(trades)
        seen: set[str] = set()
        for trade in trade_list:
            if not isinstance(trade, Trade):
                msg = (
                    "trades must implement the Trade contract "
                    f"(trade_id, notional, maturity_yrs, value_paths), got "
                    f"{type(trade).__name__}"
                )
                raise ValueError(msg)
            if trade.trade_id in seen:
                msg = f"duplicate trade_id in portfolio: {trade.trade_id!r}"
                raise ValueError(msg)
            seen.add(trade.trade_id)
        if csa is not None and not isinstance(csa, CSA):
            msg = f"csa must be a CSA instance or None, got {type(csa).__name__}"
            raise ValueError(msg)
        self._portfolio_id = portfolio_id
        self._trades = trade_list
        self._netting = netting
        self._csa = csa

    @property
    def portfolio_id(self) -> str:
        """The portfolio / netting-set identifier."""
        return self._portfolio_id

    @property
    def trades(self) -> list[Trade]:
        """The trades contained in this portfolio (insertion order)."""
        return list(self._trades)

    @property
    def trade_ids(self) -> list[str]:
        """Identifiers of the trades in the portfolio (insertion order)."""
        return [trade.trade_id for trade in self._trades]

    @property
    def netting(self) -> bool:
        """Whether positive and negative trade marks offset within the set."""
        return self._netting

    @property
    def csa(self) -> CSA | None:
        """The Credit Support Annex collateral specification, if any."""
        return self._csa


@dataclasses.dataclass(frozen=True)
class PortfolioExposureResult:
    """Simulated exposure result for a portfolio / netting set.

    Attributes:
        times_yrs: 1-D exposure date grid (years), shape ``(n_dates,)``.
        n_paths: Number of Monte Carlo paths.
        trade_mtm: Mapping of ``trade_id`` to its path-wise mark-to-market,
            shape ``(n_paths, n_dates)`` each.
        net_mtm: Signed net portfolio mark (sum of trade marks),
            shape ``(n_paths, n_dates)``.
        exposure: Positive (credit) exposure ``max(net_mtm, 0)`` (or the
            gross sum when netting is disabled), shape ``(n_paths, n_dates)``.
        negative_exposure: Negative exposure ``max(-net_mtm, 0)`` (or the
            gross negative sum when netting is disabled).
        collateral_balance: Signed CSA collateral balance (positive = held by
            the firm), shape ``(n_paths, n_dates)``; zeros when no CSA is set.
        collateralized_exposure: Credit exposure net of collateral
            ``max(net_mtm - collateral_balance, 0)``, shape ``(n_paths, n_dates)``.
        collateralized_negative_exposure: Liability net of collateral
            ``max(collateral_balance - net_mtm, 0)``, shape ``(n_paths, n_dates)``.
        domestic_df_paths: Domestic discount factors D_d(0, t_j),
            shape ``(n_paths, n_dates)`` — the discount used for XVA.
        foreign_df_paths: Foreign discount factors, shape ``(n_paths, n_dates)``
            if FX simulated.
        fx_spot_paths: Simulated FX spot paths, shape ``(n_paths, n_dates)``
            if FX simulated.
        ir_df_paths: IR discount factors, shape ``(n_paths, n_dates)`` if IR
            simulated.
        cpi_index_paths: Simulated CPI index paths, shape ``(n_paths, n_dates)``
            if inflation simulated.
    """

    times_yrs: np.ndarray
    n_paths: int
    trade_mtm: dict[str, np.ndarray]
    net_mtm: np.ndarray
    exposure: np.ndarray
    negative_exposure: np.ndarray
    collateral_balance: np.ndarray
    collateralized_exposure: np.ndarray
    collateralized_negative_exposure: np.ndarray
    domestic_df_paths: np.ndarray
    foreign_df_paths: np.ndarray
    fx_spot_paths: np.ndarray
    ir_df_paths: np.ndarray | None = None
    cpi_index_paths: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Public exposure API
# ---------------------------------------------------------------------------


def _resolve_market_models(
    fx_model: FXModel | InterestRateModel | LGMParams | InflationModel | None,
    ir_model: InterestRateModel | LGMParams | None,
    inflation_model: InflationModel | None,
) -> tuple[FXModel | None, InterestRateModel | None, InflationModel | None]:
    """Normalize positional/keyword FX, IR, and Inflation model inputs."""
    resolved_fx: FXModel | None = None
    resolved_ir_in = ir_model
    resolved_inf = inflation_model

    if isinstance(fx_model, (InterestRateModel, LGMParams)):
        if resolved_ir_in is not None:
            msg = "Cannot specify ir_model twice (positionally and by keyword)"
            raise ValueError(msg)
        resolved_ir_in = fx_model
    elif isinstance(fx_model, InflationModel):
        if resolved_inf is not None:
            msg = "Cannot specify inflation_model twice (positionally and by keyword)"
            raise ValueError(msg)
        resolved_inf = fx_model
    elif fx_model is not None:
        resolved_fx = fx_model

    if resolved_fx is None and resolved_ir_in is None and resolved_inf is None:
        msg = (
            "At least one market model (fx_model, ir_model, or inflation_model) "
            "must be provided"
        )
        raise ValueError(msg)

    resolved_ir = _get_ir_model(resolved_ir_in) if resolved_ir_in is not None else None
    return resolved_fx, resolved_ir, resolved_inf


def simulate_market(
    fx_model: (
        FXModel | InterestRateModel | LGMParams | InflationModel | None
    ) = None,
    maturity_yrs: float = 1.0,
    n_steps: int = 10,
    n_paths: int = 10_000,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    seed: int | None = 42,
    scramble: bool = True,
    rng: np.random.Generator | None = None,
    *,
    ir_model: InterestRateModel | LGMParams | None = None,
    inflation_model: InflationModel | None = None,
) -> MarketSimulation:
    """Simulate joint market-factor paths once for a scenario batch.

    Supports FX-only, IR-only, Inflation-only, or combined multi-asset
    market models. When an :class:`~xvasim.models.base.InterestRateModel` or
    :class:`~xvasim.models.base.InflationModel` is passed either as the first
    positional argument or via ``ir_model`` / ``inflation_model``, the
    corresponding rate and/or CPI trajectories are simulated on the shared
    uniform grid ``linspace(0, maturity_yrs, n_steps + 1)``.

    Args:
        fx_model: Optional FX model (or an IR/Inflation model when passed
            positionally for single-asset simulations).
        maturity_yrs: Simulation horizon in years.
        n_steps: Number of uniform simulation time steps.
        n_paths: Number of Monte Carlo paths.
        random_type: Random sequence type (:class:`RandomSequenceType` or str).
        seed: Optional random seed.
        scramble: If True, applies scrambling to QMC sequences.
        rng: Optional pre-configured NumPy generator.
        ir_model: Optional interest-rate model (or :class:`LGMParams`).
        inflation_model: Optional inflation model.

    Returns:
        :class:`MarketSimulation` on a uniform grid
        ``linspace(0, maturity_yrs, n_steps + 1)``.
    """
    if maturity_yrs <= 0.0:
        msg = f"maturity_yrs must be strictly positive, got {maturity_yrs}"
        raise ValueError(msg)
    if n_steps < 1:
        msg = f"n_steps must be at least 1, got {n_steps}"
        raise ValueError(msg)
    if n_paths < 1:
        msg = f"n_paths must be at least 1, got {n_paths}"
        raise ValueError(msg)

    fx_mdl, ir_mdl, inf_mdl = _resolve_market_models(
        fx_model, ir_model, inflation_model
    )
    times_arr = np.linspace(0.0, maturity_yrs, n_steps + 1, dtype=np.float64)

    dom_states_arr: np.ndarray | None = None
    for_states_arr: np.ndarray | None = None
    fx_spot_arr: np.ndarray | None = None
    fx_var_arr: np.ndarray | None = None
    dom_df: np.ndarray | None = None
    for_df: np.ndarray | None = None
    ir_states_arr: np.ndarray | None = None
    ir_df: np.ndarray | None = None
    cpi_arr: np.ndarray | None = None
    real_states_arr: np.ndarray | None = None
    seed_offset = 0

    if fx_mdl is not None:
        times, dom_states, for_states, fx_spot = fx_mdl.simulate_paths(
            maturity_yrs=maturity_yrs,
            n_paths=n_paths,
            n_steps=n_steps,
            rng=rng,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        times_arr = np.asarray(times, dtype=np.float64)
        dom_states_arr = np.asarray(dom_states, dtype=np.float64)
        for_states_arr = np.asarray(for_states, dtype=np.float64)
        fx_spot_arr = np.asarray(fx_spot, dtype=np.float64)
        if isinstance(fx_mdl, HestonFXModel):
            fx_var_arr = dom_states_arr

        if isinstance(fx_mdl, TwoCurrencyFXModel):
            dom_df = np.asarray(
                fx_mdl.domestic_ir_model.discount_path(times_arr, dom_states_arr),
                dtype=np.float64,
            )
            for_df = np.asarray(
                fx_mdl.foreign_ir_model.discount_path(times_arr, for_states_arr),
                dtype=np.float64,
            )
            if ir_mdl is None:
                ir_mdl = fx_mdl.domestic_ir_model
                ir_states_arr = dom_states_arr
                ir_df = dom_df
            elif ir_mdl is fx_mdl.domestic_ir_model:
                ir_states_arr = dom_states_arr
                ir_df = dom_df
        else:
            dom_df = np.tile(
                np.asarray(
                    fx_mdl.domestic_discount_factor(times_arr), dtype=np.float64
                ),
                (n_paths, 1),
            )
            for_df = np.tile(
                np.asarray(
                    fx_mdl.foreign_discount_factor(times_arr), dtype=np.float64
                ),
                (n_paths, 1),
            )
        seed_offset += 1

    if inf_mdl is not None:
        inf_seed = seed + seed_offset if seed is not None else None
        inf_res: InflationSimulationResult = inf_mdl.simulate_paths(
            maturity_yrs=maturity_yrs,
            n_paths=n_paths,
            n_steps=n_steps,
            rng=rng,
            random_type=random_type,
            seed=inf_seed,
            scramble=scramble,
        )
        times_arr = np.asarray(inf_res.times, dtype=np.float64)
        cpi_arr = np.asarray(inf_res.cpi_index, dtype=np.float64)
        real_states_arr = np.asarray(inf_res.real_states, dtype=np.float64)
        nom_df_arr = np.asarray(inf_res.nominal_discount_factors, dtype=np.float64)
        nom_states_arr = np.asarray(inf_res.nominal_states, dtype=np.float64)
        if dom_df is None:
            dom_df = nom_df_arr
        if isinstance(inf_mdl, JarrowYildirimModel):
            if ir_mdl is None:
                ir_mdl = inf_mdl.nominal_ir_model
                ir_states_arr = nom_states_arr
                ir_df = nom_df_arr
            elif ir_mdl is inf_mdl.nominal_ir_model and ir_states_arr is None:
                ir_states_arr = nom_states_arr
                ir_df = nom_df_arr
        seed_offset += 1

    if ir_mdl is not None and ir_states_arr is None:
        ir_seed = seed + seed_offset if seed is not None else None
        ir_states_arr = np.asarray(
            ir_mdl.simulate_paths(
                times=times_arr,
                n_paths=n_paths,
                rng=rng,
                random_type=random_type,
                seed=ir_seed,
                scramble=scramble,
            ),
            dtype=np.float64,
        )
        ir_df = np.asarray(
            ir_mdl.discount_path(times_arr, ir_states_arr),
            dtype=np.float64,
        )
        if dom_df is None:
            dom_df = ir_df

    zeros = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    ones = np.ones((n_paths, n_steps + 1), dtype=np.float64)
    return MarketSimulation(
        times_yrs=times_arr,
        n_paths=n_paths,
        fx_model=fx_mdl,
        fx_spot_paths=fx_spot_arr if fx_spot_arr is not None else zeros,
        domestic_state_paths=(
            dom_states_arr
            if dom_states_arr is not None
            else (ir_states_arr if ir_states_arr is not None else zeros)
        ),
        foreign_state_paths=for_states_arr if for_states_arr is not None else zeros,
        domestic_df_paths=dom_df if dom_df is not None else ones,
        foreign_df_paths=for_df if for_df is not None else ones,
        fx_variance_paths=fx_var_arr,
        ir_model=ir_mdl,
        ir_state_paths=ir_states_arr,
        ir_df_paths=ir_df,
        inflation_model=inf_mdl,
        cpi_index_paths=cpi_arr,
        real_state_paths=real_states_arr,
    )


def _check_trade_horizon(sim: MarketSimulation, portfolio: Portfolio) -> None:
    """Ensure every trade maturity stays within the simulation horizon."""
    horizon = float(sim.times_yrs[-1])
    for trade in portfolio.trades:
        if trade.maturity_yrs > horizon + 1e-12:
            msg = (
                f"trade {trade.trade_id!r} maturity {trade.maturity_yrs:.6f} exceeds "
                f"simulation horizon {horizon:.6f}"
            )
            raise ValueError(msg)


def compute_portfolio_exposure(
    portfolio: Portfolio, sim: MarketSimulation
) -> PortfolioExposureResult:
    """Value every trade and aggregate marks into a netting-set exposure.

    Args:
        portfolio: Portfolio / netting set to value.
        sim: Simulated market context (:class:`MarketSimulation`).

    Returns:
        :class:`PortfolioExposureResult` with per-trade marks, net mark,
        positive/negative exposure, the CSA collateral balance (zeros when no
        CSA is set), the collateralized exposure, and the discount-factor paths.
    """
    _check_trade_horizon(sim, portfolio)

    n_dates = sim.times_yrs.shape[0]
    trade_mtm: dict[str, np.ndarray] = {}
    for trade in portfolio.trades:
        mtm = np.asarray(trade.value_paths(sim), dtype=np.float64)
        if mtm.shape != (sim.n_paths, n_dates):
            msg = (
                f"trade {trade.trade_id!r} returned shape {mtm.shape}, expected "
                f"({sim.n_paths}, {n_dates})"
            )
            raise ValueError(msg)
        trade_mtm[trade.trade_id] = mtm

    if trade_mtm:
        net_mtm: np.ndarray = np.sum(
            list(trade_mtm.values()), axis=0, dtype=np.float64
        )
    else:
        net_mtm = np.zeros((sim.n_paths, n_dates), dtype=np.float64)

    if portfolio.netting:
        exposure = np.maximum(net_mtm, 0.0)
        negative_exposure = np.maximum(-net_mtm, 0.0)
    else:
        if trade_mtm:
            exposure = np.sum(
                [np.maximum(mtm, 0.0) for mtm in trade_mtm.values()],
                axis=0,
                dtype=np.float64,
            )
            negative_exposure = np.sum(
                [np.maximum(-mtm, 0.0) for mtm in trade_mtm.values()],
                axis=0,
                dtype=np.float64,
            )
        else:
            exposure = np.zeros((sim.n_paths, n_dates), dtype=np.float64)
            negative_exposure = np.zeros((sim.n_paths, n_dates), dtype=np.float64)

    csa = portfolio.csa
    if csa is None:
        collateral_balance = np.zeros((sim.n_paths, n_dates), dtype=np.float64)
        collateralized_exposure = np.asarray(exposure, dtype=np.float64).copy()
        collateralized_negative_exposure = np.asarray(
            negative_exposure, dtype=np.float64
        ).copy()
    else:
        collateral_balance = compute_collateral_balance(net_mtm, csa)
        residual = net_mtm - collateral_balance
        collateralized_exposure = np.maximum(residual, 0.0)
        collateralized_negative_exposure = np.maximum(-residual, 0.0)

    return PortfolioExposureResult(
        times_yrs=sim.times_yrs,
        n_paths=sim.n_paths,
        trade_mtm=trade_mtm,
        net_mtm=net_mtm,
        exposure=np.asarray(exposure, dtype=np.float64),
        negative_exposure=np.asarray(negative_exposure, dtype=np.float64),
        collateral_balance=collateral_balance,
        collateralized_exposure=np.asarray(
            collateralized_exposure, dtype=np.float64
        ),
        collateralized_negative_exposure=np.asarray(
            collateralized_negative_exposure, dtype=np.float64
        ),
        domestic_df_paths=sim.domestic_df_paths,
        foreign_df_paths=sim.foreign_df_paths,
        fx_spot_paths=sim.fx_spot_paths,
        ir_df_paths=sim.ir_df_paths,
        cpi_index_paths=sim.cpi_index_paths,
    )


def simulate_portfolio_exposure(
    portfolio: Portfolio,
    fx_model: (
        FXModel | InterestRateModel | LGMParams | InflationModel | None
    ) = None,
    maturity_yrs: float = 1.0,
    n_steps: int = 10,
    n_paths: int = 10_000,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    seed: int | None = 42,
    scramble: bool = True,
    rng: np.random.Generator | None = None,
    *,
    ir_model: InterestRateModel | LGMParams | None = None,
    inflation_model: InflationModel | None = None,
) -> PortfolioExposureResult:
    """Simulate market factors and compute the portfolio exposure in one call.

    Convenience wrapper around :func:`simulate_market` followed by
    :func:`compute_portfolio_exposure`.
    """
    sim = simulate_market(
        fx_model=fx_model,
        maturity_yrs=maturity_yrs,
        n_steps=n_steps,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
        rng=rng,
        ir_model=ir_model,
        inflation_model=inflation_model,
    )
    return compute_portfolio_exposure(portfolio, sim)


# ---------------------------------------------------------------------------
# End-to-end XVA ledger
# ---------------------------------------------------------------------------


def _marginal_pd_aligned(
    credit_spreads_ann: np.ndarray,
    source_tenors_yrs: np.ndarray,
    target_tenors_yrs: np.ndarray,
) -> np.ndarray:
    """Calibrate a CIR hazard model and return marginal PD on target tenors."""
    spreads_arr = np.asarray(credit_spreads_ann, dtype=np.float64)
    source_arr = np.asarray(source_tenors_yrs, dtype=np.float64)
    target_arr = np.asarray(target_tenors_yrs, dtype=np.float64)

    if spreads_arr.shape != source_arr.shape:
        msg = (
            f"credit_spreads_ann (shape {spreads_arr.shape}) must align with "
            f"credit_tenors_yrs (shape {source_arr.shape})"
        )
        raise ValueError(msg)

    model = CIRHazardRateModel.calibrate_from_spreads(spreads_arr, source_arr)
    surv = model.survival_probability(target_arr)
    return np.diff(1.0 - surv, prepend=0.0)


def compute_portfolio_xva(
    portfolio: Portfolio,
    fx_model: (
        FXModel | InterestRateModel | LGMParams | InflationModel | None
    ) = None,
    maturity_yrs: float = 1.0,
    n_steps: int = 10,
    counterparty_credit_spreads_ann: np.ndarray | None = None,
    own_credit_spreads_ann: np.ndarray | None = None,
    credit_tenors_yrs: np.ndarray | None = None,
    counterparty_lgd: float = 0.60,
    own_lgd: float = 0.60,
    funding_spread_borrow_ann: float = 0.005,
    funding_spread_deposit_ann: float = 0.0,
    capital_charge_ann: float = 0.08,
    regulatory_lgd: float = 0.75,
    im_scaling: float = 1.0,
    im_percentile: float = 99.0,
    collateral_rate_ann: float = 0.0,
    collateral_reinvestment_rate_ann: float | None = None,
    n_paths: int = 10_000,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    seed: int | None = 42,
    scramble: bool = True,
    chunk_size: int | None = None,
    use_numexpr: bool = True,
    percentiles: typing.Sequence[float] = (95.0, 97.5, 99.0),
    *,
    ir_model: InterestRateModel | LGMParams | None = None,
    inflation_model: InflationModel | None = None,
) -> dict[str, typing.Any]:
    r"""Compute the full XVA ledger for a portfolio in one pass.

    Simulates market factors, values the portfolio (netting set), computes
    counterparty/own marginal default probabilities from credit spreads over
    the CIR hazard-rate model, and aggregates CVA, DVA, FVA (FCA/FBA), KVA,
    MVA, and — when the portfolio carries a :class:`CSA` — COLVA via
    :func:`xvasim.cva_engine.compute_total_xva`. Credit/debit/funding/capital
    adjustments are computed on the **collateralized** exposure
    ``max(net_mtm − collateral, 0)``.

    When the portfolio :class:`CSA` carries initial-margin segregation
    (``im_segregated``), the segregated initial margin is excluded from CSA
    collateral netting and instead accounted for through the funding/IM stack.

    Args:
        portfolio: Portfolio / netting set to simulate.
        fx_model: FX market model driving the simulation.
        maturity_yrs: Simulation horizon in years.
        n_steps: Number of simulation time steps.
        counterparty_credit_spreads_ann: Counterparty CDS-style credit
            spreads (annualised) aligned with *credit_tenors_yrs*.
        own_credit_spreads_ann: The firm's own credit spreads (annualised).
        credit_tenors_yrs: Tenors (years) for the credit spreads. Defaults to
            the simulation dates strictly after ``t=0``, i.e.
            ``len(times_yrs) - 1`` pillars.
        counterparty_lgd: Counterparty loss given default (decimal).
        own_lgd: Firm's own loss given default (decimal).
        funding_spread_borrow_ann: Annualised borrowing spread (decimal).
        funding_spread_deposit_ann: Annualised deposit spread (decimal).
        capital_charge_ann: Annualised regulatory capital charge rate (decimal).
        regulatory_lgd: Regulatory loss given default (decimal).
        im_scaling: Initial-margin scaling factor α (default 1.0).
        im_percentile: Percentile confidence level for PFE-based IM (default 99.0).
        collateral_rate_ann: Annualised collateral remuneration rate over the
            funding benchmark (decimal), used for COLVA when the portfolio
            carries a :class:`CSA`. Default 0.0.
        collateral_reinvestment_rate_ann: Optional annualised collateral
            reinvestment rate (rehypothecation) overriding the
            :attr:`CSA.reinvestment_rate_ann` of the portfolio's collateral
            agreement. ``None`` resolves to the :class:`CSA` value (or 0.0 when
            no CSA is set). Default None.
        n_paths: Number of Monte Carlo paths.
        random_type: Random sequence type (:class:`RandomSequenceType` or str).
        seed: Optional random seed.
        scramble: If True, applies scrambling to QMC sequences.
        chunk_size: Optional path batch size for chunked aggregation.
        use_numexpr: If True, accelerates aggregation with numexpr.
        percentiles: Percentile levels for the PFE exposure profile.

    Returns:
        Dictionary with the XVA ledger keys (``"cva"``, ``"dva"``,
        ``"fca"``, ``"fba"``, ``"fva"``, ``"kva"``, ``"mva"``, ``"colva"``,
        ``"colva_funding"``, ``"colva_remuneration"``, ``"total_xva"``) plus
        simulation objects:

        - ``"times_yrs"`` — exposure date grid.
        - ``"net_mtm"`` / ``"exposure"`` / ``"negative_exposure"`` — signed
          net mark, positive (uncollateralized) credit exposure, and negative
          exposure arrays.
        - ``"collateral_balance"`` / ``"collateralized_exposure"`` — CSA
          collateral balance and collateralized credit exposure.
        - ``"trade_mtm"`` — per-trade mark-to-market mapping.
        - ``"domestic_df_paths"`` — domestic discount-factor paths.
        - Exposure-profile keys from
          :func:`xvasim.cva_engine.compute_exposure_profile`
          (``"expected_exposure"``, ``"epe"``, ``"max_pfe"``, ``"pfe_*"``)
          computed on the positive exposure grid ``t > 0``.
    """
    if (
        counterparty_credit_spreads_ann is None
        or own_credit_spreads_ann is None
    ):
        msg = (
            "counterparty_credit_spreads_ann and own_credit_spreads_ann "
            "must be provided"
        )
        raise ValueError(msg)

    sim_res = simulate_portfolio_exposure(
        portfolio=portfolio,
        fx_model=fx_model,
        maturity_yrs=maturity_yrs,
        n_steps=n_steps,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
        ir_model=ir_model,
        inflation_model=inflation_model,
    )

    times_arr = sim_res.times_yrs
    n_dates = times_arr.shape[0]
    if n_dates < 2:
        msg = "t >= 1 for the exposure grid."
        raise ValueError(msg)

    if credit_tenors_yrs is None:
        credit_tenors = times_arr[1:]
    else:
        credit_tenors = np.asarray(credit_tenors_yrs, dtype=np.float64)

    csa = portfolio.csa
    reinv_rate = (
        collateral_reinvestment_rate_ann
        if collateral_reinvestment_rate_ann is not None
        else (csa.reinvestment_rate_ann if csa is not None else 0.0)
    )
    im_segregated = csa.im_segregated if csa is not None else False

    collateral_balance_arr = sim_res.collateral_balance
    collateralized_exposure_arr = sim_res.collateralized_exposure
    if im_segregated:
        # Segregated initial margin is locked at the central counterparty and
        # is therefore excluded from CSA collateral netting; the segregated
        # amount is instead carried by the initial-margin funding stack.
        pfe_curve = np.percentile(sim_res.exposure, im_percentile, axis=0)
        segregated_im = im_scaling * pfe_curve
        collateral_balance_arr = sim_res.collateral_balance - segregated_im
        residual = sim_res.net_mtm - collateral_balance_arr
        collateralized_exposure_arr = np.maximum(residual, 0.0)

    exposure_steps = collateralized_exposure_arr[:, 1:]
    collateral_steps = np.asarray(collateral_balance_arr[:, 1:], dtype=np.float64)
    df_steps = np.asarray(sim_res.domestic_df_paths[:, 1:], dtype=np.float64)
    dt_steps = np.diff(times_arr)

    cp_pd = _marginal_pd_aligned(
        counterparty_credit_spreads_ann, credit_tenors, times_arr[1:]
    )
    own_pd = _marginal_pd_aligned(
        own_credit_spreads_ann, credit_tenors, times_arr[1:]
    )
    cp_pd_mat = np.tile(cp_pd, (n_paths, 1))
    own_pd_mat = np.tile(own_pd, (n_paths, 1))

    xva_ledger = compute_total_xva(
        exposure=exposure_steps,
        time_steps_yrs=dt_steps,
        discount_factor=df_steps,
        counterparty_marginal_pd=cp_pd_mat,
        own_marginal_pd=own_pd_mat,
        counterparty_lgd=counterparty_lgd,
        own_lgd=own_lgd,
        funding_spread_borrow_ann=funding_spread_borrow_ann,
        funding_spread_deposit_ann=funding_spread_deposit_ann,
        capital_charge_ann=capital_charge_ann,
        regulatory_lgd=regulatory_lgd,
        im_scaling=im_scaling,
        im_percentile=im_percentile,
        collateral_balance=collateral_steps,
        collateral_rate_ann=collateral_rate_ann,
        collateral_reinvestment_rate_ann=reinv_rate,
        chunk_size=chunk_size,
        use_numexpr=use_numexpr,
    )

    profile = compute_exposure_profile(exposure_steps, percentiles)

    result: dict[str, typing.Any] = {
        **xva_ledger,
        "times_yrs": times_arr,
        "net_mtm": sim_res.net_mtm,
        "exposure": sim_res.exposure,
        "negative_exposure": sim_res.negative_exposure,
        "collateral_balance": collateral_balance_arr,
        "collateralized_exposure": collateralized_exposure_arr,
        "trade_mtm": sim_res.trade_mtm,
        "domestic_df_paths": sim_res.domestic_df_paths,
        "foreign_df_paths": sim_res.foreign_df_paths,
        "ir_df_paths": sim_res.ir_df_paths,
        "cpi_index_paths": sim_res.cpi_index_paths,
        **profile,
    }
    return result
