"""Base abstractions and interfaces for modular stochastic models in XvaSim.

This module defines the abstract base classes and enumerations that form
the foundation of the modular stochastic modeling framework. It provides
unified interfaces for interest rate, FX, credit, and other risk factor
models.

Public API
----------
- :class:`RiskFactorType` — enumeration of supported risk factor categories.
- :class:`StochasticModel` — abstract base class for all stochastic models.
- :class:`InterestRateModel` — abstract base class for 1-factor interest rate models.
- :class:`CreditModel` — abstract base class for credit / hazard rate models.
- :class:`FXModel` — abstract base class for foreign exchange spot / market models.
- :class:`InflationModel` — abstract base class for inflation index & rate models.
"""

from __future__ import annotations

import abc
import enum
import typing

import numpy as np

from ..qmc import RandomSequenceType


class RiskFactorType(enum.Enum):
    """Enumeration of financial risk factor categories.

    Members:
        INTEREST_RATE: Interest rate and short-rate models.
        FX: Foreign exchange rate and cross-currency models.
        CREDIT: Credit spread, hazard rate, and default intensity models.
        INFLATION: Inflation index, nominal/real rate, and CPI models.
        EQUITY: Equity and stock price models.
        COMMODITY: Commodity price and convenience yield models.
    """

    INTEREST_RATE = "interest_rate"
    FX = "fx"
    CREDIT = "credit"
    INFLATION = "inflation"
    EQUITY = "equity"
    COMMODITY = "commodity"


class StochasticModel(abc.ABC):
    """Abstract base class for all stochastic risk factor models."""

    @property
    @abc.abstractmethod
    def risk_factor_type(self) -> RiskFactorType:
        """The risk factor category modeled by this instance."""
        ...

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier of the model (e.g. 'lgm', 'hull_white')."""
        ...

    @property
    def num_factors(self) -> int:
        """Number of stochastic Brownian factors driving the model (default: 1)."""
        return 1


class InterestRateModel(StochasticModel):
    """Abstract base class for single-currency interest rate models.

    Defines the contract for simulating rate dynamics, computing instantaneous
    short rates, evaluating zero-coupon bond prices, and generating path-wise
    discount factors under the risk-neutral measure.
    """

    @property
    def risk_factor_type(self) -> RiskFactorType:
        """Returns :attr:`RiskFactorType.INTEREST_RATE`."""
        return RiskFactorType.INTEREST_RATE

    @property
    @abc.abstractmethod
    def discount_curve_yrs(self) -> np.ndarray:
        """1-D array of tenor pillar points (years) for the base discount curve."""
        ...

    @property
    @abc.abstractmethod
    def discount_factors(self) -> np.ndarray:
        """1-D array of discount factors corresponding to :attr:`discount_curve_yrs`."""
        ...

    def interpolate_discount_factor(self, t: np.ndarray | float) -> np.ndarray:
        """Log-linearly interpolate (and flat-extrapolate) the base discount curve.

        Args:
            t: Query time(s) in years (scalar or array).

        Returns:
            Interpolated discount factor(s) with the same shape as *t*.
        """
        t_arr = np.asarray(t, dtype=np.float64)
        log_dfs = np.log(np.maximum(self.discount_factors, 1e-18))
        interp_log = np.interp(t_arr, self.discount_curve_yrs, log_dfs)
        return np.exp(interp_log)  # type: ignore[no-any-return]

    def instantaneous_forward(self, t: float) -> float:
        """Approximate the instantaneous forward rate f(0, t) from the curve.

        Uses a finite-difference bump of 1 day (≈ 1/365.25 yr).

        Args:
            t: Time in years.

        Returns:
            Instantaneous forward rate (annualised decimal).
        """
        bump = 1.0 / 365.25
        t_lo = max(t - bump / 2.0, 0.0)
        t_hi = t + bump / 2.0
        df_lo = float(self.interpolate_discount_factor(t_lo))
        df_hi = float(self.interpolate_discount_factor(t_hi))
        return float(-np.log(df_hi / max(df_lo, 1e-18)) / (t_hi - t_lo))

    @abc.abstractmethod
    def short_rate(self, t: float, state: np.ndarray) -> np.ndarray:
        """Compute the instantaneous short rate r(t) given the state variable(s).

        Args:
            t: Time in years.
            state: State variable values for all paths, shape ``(n_paths,)``
                or ``(n_paths, num_factors)``.

        Returns:
            Short rate array of shape ``(n_paths,)``.
        """
        ...

    @abc.abstractmethod
    def zero_coupon_bond(
        self,
        t: float,
        maturity_yrs: float,
        state: np.ndarray,
    ) -> np.ndarray:
        """Compute zero-coupon bond price P(t, T) given the state variable(s) at time t.

        Args:
            t: Current time in years.
            maturity_yrs: Bond maturity T in years (T >= t).
            state: State variable values for all paths, shape ``(n_paths,)``.

        Returns:
            Bond price array of shape ``(n_paths,)``.
        """
        ...

    @abc.abstractmethod
    def discount_path(
        self,
        times: np.ndarray,
        state_paths: np.ndarray,
    ) -> np.ndarray:
        """Compute path-wise cumulative discount factors D(0, t_i) along paths.

        .. math::
            D(0, t_i) = \\exp\\left(-\\int_0^{t_i} r(s)\\,ds\\right)

        Args:
            times: 1-D array of simulation time grid points, shape ``(n_steps + 1,)``.
            state_paths: State variable paths, shape ``(n_paths, n_steps + 1)``.

        Returns:
            Array of discount factors with shape ``(n_paths, n_steps + 1)``.
        """
        ...

    @abc.abstractmethod
    def simulate_paths(
        self,
        times: np.ndarray,
        n_paths: int,
        rng: np.random.Generator | None = None,
        dw: np.ndarray | None = None,
        random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
        seed: int | None = None,
        scramble: bool = True,
    ) -> np.ndarray:
        """Simulate state variable paths on a given time grid.

        Args:
            times: 1-D array of simulation times in years, shape ``(n_steps + 1,)``.
            n_paths: Number of Monte Carlo paths.
            rng: Optional NumPy random number generator.
            dw: Optional pre-generated Brownian increments of shape
                ``(n_paths, n_steps)``. If None, increments are generated
                using *random_type* / *rng*.
            random_type: Random sequence generator type (:class:`RandomSequenceType`
                or string, e.g. ``"pseudo"``, ``"sobol"``, ``"halton"``,
                ``"latin_hypercube"``).
            seed: Optional random seed.
            scramble: If True (default), applies scrambling to QMC sequences.

        Returns:
            Array of simulated state paths, shape ``(n_paths, n_steps + 1)``.
        """
        ...

    def swaption_price_normal(
        self,
        expiry_yrs: float,
        swap_tenor_yrs: float,
        market_normal_vol_ann: float,
        fixed_rate_ann: float,
        pay_freq_yrs: float = 0.5,
    ) -> tuple[float, float]:
        """Compute model and market swaption prices under Bachelier's normal model.

        Args:
            expiry_yrs: Swaption expiry in years.
            swap_tenor_yrs: Underlying swap tenor in years.
            market_normal_vol_ann: Market normal volatility (annualised decimal).
            fixed_rate_ann: Fixed rate of underlying swap (annualised decimal).
            pay_freq_yrs: Payment frequency in years (default: 0.5).

        Returns:
            Tuple of ``(model_price, market_price)``.
        """
        msg = f"swaption_price_normal is not supported by {self.__class__.__name__}"
        raise NotImplementedError(msg)

    def initial_state(self, n_paths: int) -> np.ndarray:
        """Return the initial state array of shape ``(n_paths,)`` at ``t = 0``."""
        return np.zeros(n_paths, dtype=np.float64)

    def step_state(
        self,
        t: float,
        dt: float,
        state: np.ndarray,
        dw: np.ndarray,
        quanto_corr_vol: float = 0.0,
    ) -> np.ndarray:
        """Advance the state variable from ``t`` to ``t + dt``.

        Args:
            t: Current simulation time in years.
            dt: Time step size in years.
            state: Current state values of shape ``(n_paths,)``.
            dw: Correlated Brownian increments of shape ``(n_paths,)``.
            quanto_corr_vol: Optional product ``rho * sigma_spot`` for Girsanov
                quanto drift adjustment under another numeraire measure.

        Returns:
            Next state values of shape ``(n_paths,)``.
        """
        n_paths = len(state)
        sim_step = self.simulate_paths(
            np.array([t, t + dt], dtype=np.float64),
            n_paths,
            dw=np.asarray(dw, dtype=np.float64).reshape(-1, 1),
        )
        return np.asarray(sim_step[:, -1], dtype=np.float64)


class CreditModel(StochasticModel):
    """Abstract base class for credit, hazard-rate, and default intensity models."""

    @property
    def risk_factor_type(self) -> RiskFactorType:
        """Returns :attr:`RiskFactorType.CREDIT`."""
        return RiskFactorType.CREDIT

    @classmethod
    def calibrate_from_spreads(
        cls,
        credit_spreads_ann: np.ndarray,
        tenors_yrs: np.ndarray,
    ) -> CreditModel:
        """Calibrate model parameters to market credit spreads.

        Args:
            credit_spreads_ann: 1-D array of market credit spreads (annualised).
            tenors_yrs: 1-D array of tenors in years.

        Returns:
            Calibrated :class:`CreditModel` instance.
        """
        msg = f"calibrate_from_spreads is not implemented for {cls.__name__}"
        raise NotImplementedError(msg)

    @abc.abstractmethod
    def survival_probability(self, tenors_yrs: np.ndarray) -> np.ndarray:
        """Compute survival probabilities P_surv(0, t) at given tenors.

        Args:
            tenors_yrs: 1-D array of maturities / tenors in years.

        Returns:
            1-D array of survival probabilities with same shape as *tenors_yrs*.
        """
        ...

    def marginal_pd(self, tenors_yrs: np.ndarray) -> np.ndarray:
        """Compute marginal default probabilities over tenor buckets [t_{i-1}, t_i].

        Args:
            tenors_yrs: 1-D array of maturities / tenors in years.

        Returns:
            1-D array of marginal default probabilities.
        """
        surv_prob = self.survival_probability(tenors_yrs)
        cum_pd = 1.0 - surv_prob
        return np.diff(cum_pd, prepend=0.0)


class FXModel(StochasticModel):
    """Abstract base class for foreign exchange (FX) market models."""

    @property
    def risk_factor_type(self) -> RiskFactorType:
        """Returns :attr:`RiskFactorType.FX`."""
        return RiskFactorType.FX

    @property
    @abc.abstractmethod
    def spot_fx(self) -> float:
        """Current spot FX rate (units of domestic per 1 foreign)."""
        ...

    @abc.abstractmethod
    def domestic_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate the domestic discount factor P_d(0, t).

        Args:
            t: Tenor(s) in years.

        Returns:
            Discount factor(s).
        """
        ...

    @abc.abstractmethod
    def foreign_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate the foreign discount factor P_f(0, t).

        Args:
            t: Tenor(s) in years.

        Returns:
            Discount factor(s).
        """
        ...

    @classmethod
    def calibrate_to_rr_bf(
        cls,
        *args: typing.Any,
        **kwargs: typing.Any,
    ) -> FXModel:
        """Calibrate model parameters to option Risk Reversal and Butterfly quotes.

        Args:
            *args: Positional arguments for calibration.
            **kwargs: Keyword arguments for calibration.

        Returns:
            Calibrated :class:`FXModel` instance.
        """
        msg = f"calibrate_to_rr_bf is not implemented for {cls.__name__}"
        raise NotImplementedError(msg)

    @abc.abstractmethod
    def simulate_paths(
        self,
        maturity_yrs: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator | None = None,
        random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
        seed: int | None = None,
        scramble: bool = True,
    ) -> typing.Any:
        """Simulate joint state and FX spot paths under the domestic measure."""
        ...


class InflationModel(StochasticModel):
    """Abstract base class for inflation models (CPI index & rate dynamics)."""

    @property
    def risk_factor_type(self) -> RiskFactorType:
        """Returns :attr:`RiskFactorType.INFLATION`."""
        return RiskFactorType.INFLATION

    @property
    @abc.abstractmethod
    def base_cpi(self) -> float:
        """Base / current Consumer Price Index (CPI) level I(0)."""
        ...

    @abc.abstractmethod
    def forward_cpi(self, maturity_yrs: float) -> float:
        """Compute expected forward CPI E[I(T)] under the nominal measure.

        Args:
            maturity_yrs: Maturity horizon in years.

        Returns:
            Forward CPI level.
        """
        ...

    @abc.abstractmethod
    def zero_coupon_inflation_swap_rate(self, maturity_yrs: float) -> float:
        """Compute the analytical fair zero-coupon inflation swap (ZCIS) rate K_ZC(T).

        .. math::
            K_{ZC}(T) = \\left(\\frac{\\mathbb{E}[I(T)]}{I(0)}\\right)^{1/T} - 1

        Args:
            maturity_yrs: Swap maturity in years.

        Returns:
            Fair annualised zero-coupon swap rate.
        """
        ...

    @abc.abstractmethod
    def simulate_paths(
        self,
        maturity_yrs: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator | None = None,
        random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
        seed: int | None = None,
        scramble: bool = True,
    ) -> typing.Any:
        """Simulate joint nominal rate, real rate, and CPI index paths.

        Args:
            maturity_yrs: Simulation horizon in years.
            n_paths: Number of Monte Carlo simulation paths.
            n_steps: Number of discrete time steps.
            rng: Optional NumPy random generator.
            random_type: Random sequence generator type.
            seed: Optional random seed.
            scramble: If True, applies scrambling to QMC sequences.

        Returns:
            Simulation results containing time grid, state paths, and CPI index paths.
        """
        ...
