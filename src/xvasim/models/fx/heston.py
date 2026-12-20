"""Heston stochastic volatility model for foreign exchange (FX) simulation.

This module implements the Heston (1993) stochastic volatility model tailored
for cross-currency FX spot dynamics under the domestic risk-neutral measure.

Public API
----------
- :class:`HestonFXParams` — parameter container for the Heston FX model.
- :class:`HestonFXModel` — Heston FX stochastic volatility market model class.
- :func:`convert_rr_bf_to_strikes_and_vols` — convert RR/BF quotes to strikes & vols.
- :func:`malz_delta_smile` — evaluate Malz (1997) continuous smile function.
"""

from __future__ import annotations

import dataclasses
import itertools
import typing

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

from ...jit import heston_simulate_paths_kernel
from ...qmc import RandomSequenceType, generate_normal_draws
from ..base import FXModel
from ..registry import ModelRegistry

__all__ = [
    "HestonFXModel",
    "HestonFXParams",
    "convert_rr_bf_to_strikes_and_vols",
    "malz_delta_smile",
]

_LEWIS_PANEL_NODES = 32
_LEWIS_PANEL_EDGES = (0.0, 2.0, 8.0, 24.0, 72.0, 200.0, 600.0, 1800.0)


def _build_lewis_quadrature_grid() -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre nodes and weights for Lewis Fourier integrals."""
    nodes, weights = leggauss(_LEWIS_PANEL_NODES)
    u_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for lo, hi in itertools.pairwise(_LEWIS_PANEL_EDGES):
        half_w = 0.5 * (hi - lo)
        u_parts.append(half_w * (nodes + 1.0) + lo)
        w_parts.append(half_w * weights)
    return np.concatenate(u_parts), np.concatenate(w_parts)


_LEWIS_U_GRID, _LEWIS_DU_GRID = _build_lewis_quadrature_grid()


@dataclasses.dataclass(frozen=True)
class HestonFXParams:
    """Parameters for the Heston stochastic volatility FX model.

    Attributes:
        spot_fx: Current spot FX rate (units of domestic per 1 foreign).
        v_0: Initial variance of the FX rate process (v_0 >= 0).
        kappa_ann: Mean-reversion speed of the variance process (kappa > 0).
        theta_ann: Long-term mean variance (theta > 0).
        sigma_v_ann: Volatility of the variance process (vol-of-vol, sigma_v >= 0).
        rho: Correlation between spot FX and variance Brownian motions (-1 <= rho <= 1).
        domestic_rate_ann: Constant annualised domestic risk-free rate.
        foreign_rate_ann: Constant annualised foreign risk-free rate.
        discount_curve_domestic_yrs: Optional domestic curve tenors.
        discount_factors_domestic: Optional domestic discount factors.
        discount_curve_foreign_yrs: Optional foreign curve tenors.
        discount_factors_foreign: Optional foreign discount factors.
    """

    spot_fx: float
    v_0: float
    kappa_ann: float
    theta_ann: float
    sigma_v_ann: float
    rho: float
    domestic_rate_ann: float = 0.0
    foreign_rate_ann: float = 0.0
    discount_curve_domestic_yrs: np.ndarray | None = None
    discount_factors_domestic: np.ndarray | None = None
    discount_curve_foreign_yrs: np.ndarray | None = None
    discount_factors_foreign: np.ndarray | None = None


@ModelRegistry.register("fx", "heston")
@ModelRegistry.register("fx", "heston_fx")
class HestonFXModel(FXModel):
    """Heston stochastic volatility FX market model.

    Under the domestic risk-neutral measure, the spot FX and instantaneous
    variance dynamics are:

    .. math::
        \\frac{dS(t)}{S(t)} = (r_d(t) - r_f(t))\\,dt + \\sqrt{v(t)}\\,dW_S(t)

    .. math::
        dv(t) = \\kappa (\\theta - v(t))\\,dt + \\sigma_v \\sqrt{v(t)}\\,dW_v(t)

    where :math:`d\\langle W_S, W_v \\rangle_t = \\rho\\,dt`.
    """

    def __init__(
        self,
        params: HestonFXParams | None = None,
        *,
        spot_fx: float = 1.0,
        v_0: float = 0.04,
        kappa_ann: float = 2.0,
        theta_ann: float = 0.04,
        sigma_v_ann: float = 0.20,
        rho: float = -0.5,
        domestic_rate_ann: float = 0.0,
        foreign_rate_ann: float = 0.0,
        discount_curve_domestic_yrs: np.ndarray | None = None,
        discount_factors_domestic: np.ndarray | None = None,
        discount_curve_foreign_yrs: np.ndarray | None = None,
        discount_factors_foreign: np.ndarray | None = None,
    ) -> None:
        """Initialize the Heston FX stochastic volatility model.

        Args:
            params: Optional :class:`HestonFXParams` instance.
            spot_fx: Current spot FX rate (units of domestic per 1 foreign).
            v_0: Initial variance (v_0 >= 0).
            kappa_ann: Mean-reversion speed of variance (kappa > 0).
            theta_ann: Long-term variance mean (theta > 0).
            sigma_v_ann: Volatility of variance (vol-of-vol >= 0).
            rho: Correlation between spot and variance Brownian motions
                (-1 <= rho <= 1).
            domestic_rate_ann: Constant domestic interest rate (annualised).
            foreign_rate_ann: Constant foreign interest rate (annualised).
            discount_curve_domestic_yrs: Optional domestic curve tenors.
            discount_factors_domestic: Optional domestic discount factors.
            discount_curve_foreign_yrs: Optional foreign curve tenors.
            discount_factors_foreign: Optional foreign discount factors.
        """
        if params is not None:
            self._params = params
        else:
            if spot_fx <= 0.0:
                msg = f"spot_fx must be strictly positive, got {spot_fx}"
                raise ValueError(msg)
            if v_0 < 0.0:
                msg = f"v_0 must be non-negative, got {v_0}"
                raise ValueError(msg)
            if kappa_ann <= 0.0:
                msg = f"kappa_ann must be strictly positive, got {kappa_ann}"
                raise ValueError(msg)
            if theta_ann < 0.0:
                msg = f"theta_ann must be non-negative, got {theta_ann}"
                raise ValueError(msg)
            if sigma_v_ann < 0.0:
                msg = f"sigma_v_ann must be non-negative, got {sigma_v_ann}"
                raise ValueError(msg)
            if not (-1.0 <= rho <= 1.0):
                msg = f"rho must be in [-1, 1], got {rho}"
                raise ValueError(msg)

            self._params = HestonFXParams(
                spot_fx=spot_fx,
                v_0=v_0,
                kappa_ann=kappa_ann,
                theta_ann=theta_ann,
                sigma_v_ann=sigma_v_ann,
                rho=rho,
                domestic_rate_ann=domestic_rate_ann,
                foreign_rate_ann=foreign_rate_ann,
                discount_curve_domestic_yrs=(
                    np.asarray(discount_curve_domestic_yrs, dtype=np.float64)
                    if discount_curve_domestic_yrs is not None
                    else None
                ),
                discount_factors_domestic=(
                    np.asarray(discount_factors_domestic, dtype=np.float64)
                    if discount_factors_domestic is not None
                    else None
                ),
                discount_curve_foreign_yrs=(
                    np.asarray(discount_curve_foreign_yrs, dtype=np.float64)
                    if discount_curve_foreign_yrs is not None
                    else None
                ),
                discount_factors_foreign=(
                    np.asarray(discount_factors_foreign, dtype=np.float64)
                    if discount_factors_foreign is not None
                    else None
                ),
            )

        if self._params.spot_fx <= 0.0:
            msg = f"spot_fx must be strictly positive, got {self._params.spot_fx}"
            raise ValueError(msg)
        if self._params.v_0 < 0.0:
            msg = f"v_0 must be non-negative, got {self._params.v_0}"
            raise ValueError(msg)
        if self._params.kappa_ann <= 0.0:
            msg = f"kappa_ann must be strictly positive, got {self._params.kappa_ann}"
            raise ValueError(msg)
        if self._params.theta_ann < 0.0:
            msg = f"theta_ann must be non-negative, got {self._params.theta_ann}"
            raise ValueError(msg)
        if self._params.sigma_v_ann < 0.0:
            msg = f"sigma_v_ann must be non-negative, got {self._params.sigma_v_ann}"
            raise ValueError(msg)
        if not (-1.0 <= self._params.rho <= 1.0):
            msg = f"rho must be in [-1, 1], got {self._params.rho}"
            raise ValueError(msg)

        self._spot_fx = self._params.spot_fx
        self._v_0 = self._params.v_0
        self._kappa_ann = self._params.kappa_ann
        self._theta_ann = self._params.theta_ann
        self._sigma_v_ann = self._params.sigma_v_ann
        self._rho = self._params.rho
        self._domestic_rate_ann = self._params.domestic_rate_ann
        self._foreign_rate_ann = self._params.foreign_rate_ann
        self._dom_curve_yrs = self._params.discount_curve_domestic_yrs
        self._dom_dfs = self._params.discount_factors_domestic
        self._for_curve_yrs = self._params.discount_curve_foreign_yrs
        self._for_dfs = self._params.discount_factors_foreign

    @classmethod
    def from_params(cls, params: HestonFXParams) -> HestonFXModel:
        """Construct a HestonFXModel from a parameters object."""
        return cls(params=params)

    @classmethod
    def calibrate_to_rr_bf(
        cls,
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
    ) -> HestonFXModel:
        """Calibrate Heston model parameters to Risk Reversal and Butterfly quotes.

        Fits initial variance v_0, long-term variance theta, vol-of-vol sigma_v,
        correlation rho, and optionally mean-reversion kappa to match market
        implied volatilities across ATM, 25-delta, and optional 10-delta options.

        Args:
            spot_fx: Spot exchange rate S_0 (domestic per unit foreign).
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
            fixed_kappa: Optional fixed mean-reversion speed. If None, kappa is
                calibrated alongside other parameters.
            initial_params: Optional starting parameter guess.
            delta_type: Delta convention: 'forward' (default) or 'spot'.
            atm_convention: ATM strike convention: 'atm_forward' (default) or 'dns'.
            max_iter: Maximum number of L-BFGS-B optimization iterations.

        Returns:
            Calibrated :class:`HestonFXModel` instance.

        Raises:
            ValueError: If inputs are invalid or array lengths mismatch.
            RuntimeError: If the calibration optimization fails to converge.
        """
        if spot_fx <= 0.0:
            msg = f"spot_fx must be strictly positive, got {spot_fx}"
            raise ValueError(msg)

        maturities = np.atleast_1d(np.asarray(maturity_yrs, dtype=np.float64))
        atm_vols = np.atleast_1d(np.asarray(atm_vol_ann, dtype=np.float64))
        rr_25 = np.atleast_1d(np.asarray(rr_25_ann, dtype=np.float64))
        bf_25 = np.atleast_1d(np.asarray(bf_25_ann, dtype=np.float64))

        m_len = len(maturities)
        if not (
            len(atm_vols) == m_len
            and len(rr_25) == m_len
            and len(bf_25) == m_len
        ):
            msg = (
                f"maturity_yrs, atm_vol_ann, rr_25_ann, bf_25_ann must have "
                f"identical length, got lengths "
                f"{[m_len, len(atm_vols), len(rr_25), len(bf_25)]}"
            )
            raise ValueError(msg)

        if np.any(maturities <= 0.0):
            msg = "All maturity_yrs must be strictly positive."
            raise ValueError(msg)
        if np.any(atm_vols <= 0.0):
            msg = "All atm_vol_ann must be strictly positive."
            raise ValueError(msg)

        rr_10 = (
            np.atleast_1d(np.asarray(rr_10_ann, dtype=np.float64))
            if rr_10_ann is not None
            else None
        )
        bf_10 = (
            np.atleast_1d(np.asarray(bf_10_ann, dtype=np.float64))
            if bf_10_ann is not None
            else None
        )
        if (rr_10 is not None) != (bf_10 is not None):
            msg = "Both rr_10_ann and bf_10_ann must be provided together."
            raise ValueError(msg)
        if rr_10 is not None and len(rr_10) != m_len:
            msg = (
                f"rr_10_ann length ({len(rr_10)}) must match "
                f"maturity_yrs length ({m_len})"
            )
            raise ValueError(msg)
        if bf_10 is not None and len(bf_10) != m_len:
            msg = (
                f"bf_10_ann length ({len(bf_10)}) must match "
                f"maturity_yrs length ({m_len})"
            )
            raise ValueError(msg)

        all_quotes: list[tuple[float, float, str, float, float]] = []
        for idx in range(m_len):
            t_m = float(maturities[idx])
            atm_m = float(atm_vols[idx])
            rr25_m = float(rr_25[idx])
            bf25_m = float(bf_25[idx])
            rr10_m = float(rr_10[idx]) if rr_10 is not None else None
            bf10_m = float(bf_10[idx]) if bf_10 is not None else None

            data_m = convert_rr_bf_to_strikes_and_vols(
                spot_fx=spot_fx,
                maturity_yrs=t_m,
                atm_vol_ann=atm_m,
                rr_25_ann=rr25_m,
                bf_25_ann=bf25_m,
                rr_10_ann=rr10_m,
                bf_10_ann=bf10_m,
                domestic_rate_ann=domestic_rate_ann,
                foreign_rate_ann=foreign_rate_ann,
                discount_curve_domestic_yrs=discount_curve_domestic_yrs,
                discount_factors_domestic=discount_factors_domestic,
                discount_curve_foreign_yrs=discount_curve_foreign_yrs,
                discount_factors_foreign=discount_factors_foreign,
                delta_type=delta_type,
                atm_convention=atm_convention,
            )
            df_d_m = float(data_m["df_domestic"])
            f_m = float(data_m["forward"])
            sqrt_t_m = np.sqrt(t_m)

            for k_val, v_val, opt_type, p_mkt in zip(
                data_m["strikes"],
                data_m["vols"],
                data_m["option_types"],
                data_m["market_prices"],
                strict=True,
            ):
                d1 = (
                    np.log(f_m / k_val) + 0.5 * (v_val**2) * t_m
                ) / (v_val * sqrt_t_m)
                vega = (
                    df_d_m
                    * f_m
                    * sqrt_t_m
                    * float(np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi))
                )
                all_quotes.append(
                    (
                        t_m,
                        float(k_val),
                        str(opt_type),
                        float(p_mkt),
                        max(vega, 1e-6),
                    )
                )

        def objective(x: np.ndarray) -> float:
            if fixed_kappa is not None:
                v0_c, theta_c, sigv_c, rho_c = x
                kap_c = fixed_kappa
            else:
                v0_c, kap_c, theta_c, sigv_c, rho_c = x

            if (
                v0_c <= 0.0
                or theta_c <= 0.0
                or sigv_c < 0.0
                or abs(rho_c) >= 1.0
                or kap_c <= 0.0
            ):
                return 1e8

            m_inst = cls(
                spot_fx=spot_fx,
                v_0=float(v0_c),
                kappa_ann=float(kap_c),
                theta_ann=float(theta_c),
                sigma_v_ann=float(sigv_c),
                rho=float(rho_c),
                domestic_rate_ann=domestic_rate_ann,
                foreign_rate_ann=foreign_rate_ann,
                discount_curve_domestic_yrs=discount_curve_domestic_yrs,
                discount_factors_domestic=discount_factors_domestic,
                discount_curve_foreign_yrs=discount_curve_foreign_yrs,
                discount_factors_foreign=discount_factors_foreign,
            )

            total_loss = 0.0
            for t_val, k_val, opt_type, p_mkt, vega_val in all_quotes:
                try:
                    p_h = m_inst.closed_form_option_price(k_val, t_val, opt_type)
                    err = (p_h - p_mkt) / vega_val
                    total_loss += err * err
                except (
                    ValueError,
                    ZeroDivisionError,
                    FloatingPointError,
                    OverflowError,
                ):
                    return 1e8
            return float(total_loss)

        if initial_params is not None:
            if fixed_kappa is not None:
                x0 = [
                    initial_params.v_0,
                    initial_params.theta_ann,
                    initial_params.sigma_v_ann,
                    initial_params.rho,
                ]
            else:
                x0 = [
                    initial_params.v_0,
                    initial_params.kappa_ann,
                    initial_params.theta_ann,
                    initial_params.sigma_v_ann,
                    initial_params.rho,
                ]
        else:
            v0_init = float(atm_vols[0] ** 2)
            theta_init = float(atm_vols[-1] ** 2)
            rho_init = float(
                np.clip(rr_25[0] / max(2.0 * atm_vols[0], 1e-6), -0.75, 0.75)
            )
            sigma_v_init = float(np.clip(4.0 * bf_25[0], 0.05, 1.5))
            if fixed_kappa is not None:
                x0 = [v0_init, theta_init, sigma_v_init, rho_init]
            else:
                x0 = [v0_init, 2.0, theta_init, sigma_v_init, rho_init]

        if fixed_kappa is not None:
            bounds = [
                (1e-5, 1.5),
                (1e-5, 1.5),
                (1e-4, 3.0),
                (-0.999, 0.999),
            ]
        else:
            bounds = [
                (1e-5, 1.5),
                (0.05, 20.0),
                (1e-5, 1.5),
                (1e-4, 3.0),
                (-0.999, 0.999),
            ]

        opt_res = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": 1e-10},
        )
        if not opt_res.success and opt_res.fun > 1e-2:
            msg = f"Heston calibration to RR/BF failed to converge: {opt_res.message}"
            raise RuntimeError(msg)

        if fixed_kappa is not None:
            calib_v0, calib_theta, calib_sigma_v, calib_rho = opt_res.x
            calib_kappa = fixed_kappa
        else:
            calib_v0, calib_kappa, calib_theta, calib_sigma_v, calib_rho = opt_res.x

        return cls(
            spot_fx=spot_fx,
            v_0=float(calib_v0),
            kappa_ann=float(calib_kappa),
            theta_ann=float(calib_theta),
            sigma_v_ann=float(calib_sigma_v),
            rho=float(calib_rho),
            domestic_rate_ann=domestic_rate_ann,
            foreign_rate_ann=foreign_rate_ann,
            discount_curve_domestic_yrs=discount_curve_domestic_yrs,
            discount_factors_domestic=discount_factors_domestic,
            discount_curve_foreign_yrs=discount_curve_foreign_yrs,
            discount_factors_foreign=discount_factors_foreign,
        )

    @property
    def params(self) -> HestonFXParams:
        """The underlying :class:`HestonFXParams`."""
        return self._params

    @property
    def model_name(self) -> str:
        """Returns 'heston'."""
        return "heston"

    @property
    def num_factors(self) -> int:
        """Returns 2 (spot Brownian factor and variance Brownian factor)."""
        return 2

    @property
    def spot_fx(self) -> float:
        """Current spot FX rate."""
        return self._spot_fx

    @property
    def v_0(self) -> float:
        """Initial variance."""
        return self._v_0

    @property
    def kappa_ann(self) -> float:
        """Mean-reversion speed of variance."""
        return self._kappa_ann

    @property
    def theta_ann(self) -> float:
        """Long-term mean variance."""
        return self._theta_ann

    @property
    def sigma_v_ann(self) -> float:
        """Volatility of variance (vol-of-vol)."""
        return self._sigma_v_ann

    @property
    def rho(self) -> float:
        """Correlation between spot and variance innovations."""
        return self._rho

    @property
    def domestic_rate_ann(self) -> float:
        """Constant annualised domestic interest rate."""
        return self._domestic_rate_ann

    @property
    def foreign_rate_ann(self) -> float:
        """Constant annualised foreign interest rate."""
        return self._foreign_rate_ann

    @property
    def is_feller_satisfied(self) -> bool:
        """Check whether the Feller condition 2*kappa*theta > sigma_v^2 holds.

        When satisfied, the variance process is strictly positive almost surely.
        """
        return 2.0 * self._kappa_ann * self._theta_ann > self._sigma_v_ann**2

    def domestic_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate the domestic discount factor P_d(0, t).

        Args:
            t: Tenor(s) in years.

        Returns:
            Discount factor(s).
        """
        t_arr = np.asarray(t, dtype=np.float64)
        if self._dom_curve_yrs is not None and self._dom_dfs is not None:
            log_dfs = np.log(np.maximum(self._dom_dfs, 1e-18))
            interp_log = np.interp(t_arr, self._dom_curve_yrs, log_dfs)
            return np.asarray(np.exp(interp_log), dtype=np.float64)
        return np.asarray(np.exp(-self._domestic_rate_ann * t_arr), dtype=np.float64)

    def foreign_discount_factor(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate the foreign discount factor P_f(0, t).

        Args:
            t: Tenor(s) in years.

        Returns:
            Discount factor(s).
        """
        t_arr = np.asarray(t, dtype=np.float64)
        if self._for_curve_yrs is not None and self._for_dfs is not None:
            log_dfs = np.log(np.maximum(self._for_dfs, 1e-18))
            interp_log = np.interp(t_arr, self._for_curve_yrs, log_dfs)
            return np.asarray(np.exp(interp_log), dtype=np.float64)
        return np.asarray(np.exp(-self._foreign_rate_ann * t_arr), dtype=np.float64)

    def forward_rate(self, maturity_yrs: float) -> float:
        """Compute the theoretical FX forward rate F(0, T).

        Args:
            maturity_yrs: Forward maturity in years.

        Returns:
            FX forward rate.
        """
        df_d = float(self.domestic_discount_factor(maturity_yrs))
        df_f = float(self.foreign_discount_factor(maturity_yrs))
        return self._spot_fx * df_f / max(df_d, 1e-18)

    def _characteristic_function(
        self,
        u: float,
        tau: float,
        j: int,
    ) -> complex:
        """Evaluate the Heston characteristic function f_j(u) using Albrecher et al.

        Args:
            u: Integration frequency variable.
            tau: Time to expiry in years.
            j: 1 for asset-measure characteristic function, 2 for domestic measure.

        Returns:
            Complex characteristic value.
        """
        kappa = self._kappa_ann
        theta = self._theta_ann
        sigma_v = max(self._sigma_v_ann, 1e-7)
        rho = self._rho
        v0 = self._v_0
        s0 = self._spot_fx

        df_d = float(self.domestic_discount_factor(tau))
        df_f = float(self.foreign_discount_factor(tau))
        r_d = -np.log(max(df_d, 1e-18)) / tau
        r_f = -np.log(max(df_f, 1e-18)) / tau

        if j == 1:
            u_j = 0.5
            b_j = kappa - rho * sigma_v
        else:
            u_j = -0.5
            b_j = kappa

        i = 1j
        d = np.sqrt(
            (rho * sigma_v * u * i - b_j) ** 2 - sigma_v**2 * (2 * u_j * u * i - u**2)
        )
        g = (b_j - rho * sigma_v * u * i - d) / (b_j - rho * sigma_v * u * i + d)

        # Little Heston Trap stable formulation
        c = (r_d - r_f) * u * i * tau + (kappa * theta / (sigma_v**2)) * (
            (b_j - rho * sigma_v * u * i - d) * tau
            - 2.0 * np.log((1.0 - g * np.exp(-d * tau)) / (1.0 - g))
        )
        d_val = (
            (b_j - rho * sigma_v * u * i - d)
            / (sigma_v**2)
            * ((1.0 - np.exp(-d * tau)) / (1.0 - g * np.exp(-d * tau)))
        )

        val: complex = complex(np.exp(c + d_val * v0 + i * u * np.log(s0)))
        return val

    def closed_form_option_price(
        self,
        strike: float,
        maturity_yrs: float,
        option_type: str = "call",
        notional: float = 1.0,
    ) -> float:
        """Compute European option price via Heston semi-analytical integration.

        Args:
            strike: Option strike (domestic per foreign).
            maturity_yrs: Option maturity in years.
            option_type: 'call' or 'put'.
            notional: Option notional in foreign currency units.

        Returns:
            Option premium in domestic currency.
        """
        if strike <= 0.0:
            msg = f"strike must be strictly positive, got {strike}"
            raise ValueError(msg)
        if maturity_yrs <= 0.0:
            msg = f"maturity_yrs must be strictly positive, got {maturity_yrs}"
            raise ValueError(msg)

        ln_k = np.log(strike)
        tau = maturity_yrs

        def integrand_1(u: float) -> float:
            if u < 1e-12:
                return 0.0
            cf = self._characteristic_function(u, tau, j=1)
            val = (np.exp(-1j * u * ln_k) * cf) / (1j * u)
            return float(val.real)

        def integrand_2(u: float) -> float:
            if u < 1e-12:
                return 0.0
            cf = self._characteristic_function(u, tau, j=2)
            val = (np.exp(-1j * u * ln_k) * cf) / (1j * u)
            return float(val.real)

        int_1, _ = quad(integrand_1, 0.0, 100.0, limit=100)
        int_2, _ = quad(integrand_2, 0.0, 100.0, limit=100)

        p1 = 0.5 + (1.0 / np.pi) * int_1
        p2 = 0.5 + (1.0 / np.pi) * int_2

        # Bound probabilities
        p1 = max(0.0, min(1.0, p1))
        p2 = max(0.0, min(1.0, p2))

        df_d = float(self.domestic_discount_factor(tau))
        df_f = float(self.foreign_discount_factor(tau))

        call_price = self._spot_fx * df_f * p1 - strike * df_d * p2
        call_price = max(0.0, call_price)

        is_call = option_type.strip().lower() == "call"
        if is_call:
            return notional * call_price

        # Put via Put-Call Parity
        put_price = call_price - self._spot_fx * df_f + strike * df_d
        return notional * max(0.0, put_price)

    def conditional_option_price(
        self,
        spot: float | np.ndarray,
        variance: float | np.ndarray,
        strike: float,
        remaining_maturity_yrs: float,
        option_type: str = "call",
        notional: float = 1.0,
        domestic_df: float | np.ndarray | None = None,
        foreign_df: float | np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized European FX option price conditional on spot and variance.

        Uses the Lewis (2001) single-integral Fourier representation under the
        Albrecher et al. (2007) Little Heston Trap characteristic function with a
        path-wise Black-Scholes control variate matching the expected integrated
        variance over ``remaining_maturity_yrs``. When ``sigma_v_ann < 1e-6``,
        reduces directly to the exact deterministic-variance Black-76 formula.

        Args:
            spot: Spot FX rate(s) ``S(t)``.
            variance: Instantaneous variance(s) ``v(t)`` (clamped to ``>= 0``).
            strike: Option strike (domestic per foreign, strictly positive).
            remaining_maturity_yrs: Remaining time to expiry ``T - t`` in years
                (strictly positive).
            option_type: ``"call"`` or ``"put"``.
            notional: Option notional in foreign currency units.
            domestic_df: Optional conditional domestic discount factor(s)
                ``P_d(t, T)``. Defaults to ``self.domestic_discount_factor(tau)``.
            foreign_df: Optional conditional foreign discount factor(s)
                ``P_f(t, T)``. Defaults to ``self.foreign_discount_factor(tau)``.

        Returns:
            Array of conditional option prices in domestic currency matching the
            broadcast shape of the inputs.
        """
        if strike <= 0.0:
            msg = f"strike must be strictly positive, got {strike}"
            raise ValueError(msg)
        if remaining_maturity_yrs <= 0.0:
            msg = (
                "remaining_maturity_yrs must be strictly positive, "
                f"got {remaining_maturity_yrs}"
            )
            raise ValueError(msg)
        opt_norm = option_type.strip().lower()
        if opt_norm not in ("call", "put"):
            msg = f"option_type must be 'call' or 'put', got {option_type!r}"
            raise ValueError(msg)

        p_d_raw = (
            self.domestic_discount_factor(remaining_maturity_yrs)
            if domestic_df is None
            else domestic_df
        )
        p_f_raw = (
            self.foreign_discount_factor(remaining_maturity_yrs)
            if foreign_df is None
            else foreign_df
        )
        spot_arr, var_arr, p_d_arr, p_f_arr = np.broadcast_arrays(
            np.asarray(spot, dtype=np.float64),
            np.asarray(variance, dtype=np.float64),
            np.asarray(p_d_raw, dtype=np.float64),
            np.asarray(p_f_raw, dtype=np.float64),
        )
        orig_shape = spot_arr.shape
        spot_flat = np.maximum(spot_arr.ravel(), 1e-18)
        var_flat = np.maximum(var_arr.ravel(), 0.0)
        p_d_flat = np.maximum(p_d_arr.ravel(), 1e-18)
        p_f_flat = np.maximum(p_f_arr.ravel(), 0.0)

        tau = remaining_maturity_yrs
        kappa = self._kappa_ann
        theta = self._theta_ann
        sigma_v = self._sigma_v_ann
        rho = self._rho

        fwd = spot_flat * p_f_flat / p_d_flat
        x_log = np.log(np.maximum(fwd, 1e-18) / strike)
        mean_rev_factor = (1.0 - np.exp(-kappa * tau)) / kappa
        w = np.maximum(theta * tau + (var_flat - theta) * mean_rev_factor, 0.0)
        vol_sqrt = np.sqrt(w)

        safe_vol = np.where(vol_sqrt > 1e-12, vol_sqrt, 1.0)
        d1 = np.where(vol_sqrt > 1e-12, (x_log + 0.5 * w) / safe_vol, 0.0)
        intrinsic_call = p_d_flat * np.maximum(fwd - strike, 0.0)
        bs_call = np.where(
            vol_sqrt > 1e-12,
            p_d_flat * (fwd * ndtr(d1) - strike * ndtr(d1 - vol_sqrt)),
            intrinsic_call,
        )

        if sigma_v < 1e-6 or spot_flat.size == 0:
            call_price = bs_call
        else:
            u_grid = _LEWIS_U_GRID
            du_grid = _LEWIS_DU_GRID
            xi = u_grid - 0.5j
            beta = kappa - rho * sigma_v * 1j * xi
            d = np.sqrt(beta**2 + (sigma_v**2) * (u_grid**2 + 0.25))
            g = (beta - d) / (beta + d)
            exp_dt = np.exp(-d * tau)
            sig_sq = sigma_v**2
            c_val = (kappa * theta / sig_sq) * (
                (beta - d) * tau - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
            )
            d_val = ((beta - d) / sig_sq) * (
                (1.0 - exp_dt) / (1.0 - g * exp_dt)
            )

            v_min = float(np.min(var_flat))
            w_min = float(np.min(w))
            mag = np.maximum(
                np.abs(np.exp(c_val + d_val * v_min)),
                np.exp(-0.5 * (u_grid**2 + 0.25) * w_min),
            )
            active = mag > 1e-12
            active[:_LEWIS_PANEL_NODES] = True
            u_act = u_grid[active]
            du_act = du_grid[active]
            c_act = c_val[active]
            d_act = d_val[active]
            denom = u_act**2 + 0.25

            n_pts = spot_flat.size
            integral = np.empty(n_pts, dtype=np.float64)
            batch_size = 4096
            for start in range(0, n_pts, batch_size):
                end = min(start + batch_size, n_pts)
                phi_h = np.exp(
                    c_act[None, :] + d_act[None, :] * var_flat[start:end, None]
                )
                phi_bs = np.exp(
                    -0.5 * denom[None, :] * w[start:end, None]
                )
                osc = np.exp(1j * u_act[None, :] * x_log[start:end, None])
                integrand = np.real(osc * (phi_h - phi_bs)) / denom[None, :]
                integral[start:end] = integrand @ du_act

            raw_call = (
                bs_call
                - p_d_flat * np.sqrt(np.maximum(fwd, 0.0) * strike) / np.pi * integral
            )
            call_price = np.clip(raw_call, intrinsic_call, p_d_flat * fwd)

        if opt_norm == "call":
            return (notional * call_price).reshape(orig_shape)
        put_price = np.maximum(call_price - p_d_flat * (fwd - strike), 0.0)
        return (notional * put_price).reshape(orig_shape)

    def simulate_paths(
        self,
        maturity_yrs: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator | None = None,
        random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
        seed: int | None = None,
        scramble: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Simulate joint variance and spot FX paths under the domestic measure.

        Employs the Full Truncation Euler-Maruyama scheme (Lord et al. 2010).

        Args:
            maturity_yrs: Simulation horizon in years.
            n_paths: Number of Monte Carlo paths.
            n_steps: Number of time steps.
            rng: Optional NumPy random Generator.
            random_type: Random sequence generator type (:class:`RandomSequenceType`
                or str).
            seed: Optional random seed.
            scramble: If True, scrambles QMC sequences.

        Returns:
            ``(times, v_paths, x_for, fx_spot)`` — simulated time grid, variance
            paths, dummy state array, and FX spot paths.
        """
        dt = maturity_yrs / n_steps
        sqrt_dt = np.sqrt(dt)
        times = np.linspace(0.0, maturity_yrs, n_steps + 1)
        x_dummy = np.zeros((n_paths, n_steps + 1), dtype=np.float64)

        z_all = generate_normal_draws(
            n_paths=n_paths,
            dimension=2 * n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
            rng=rng,
        ).reshape(n_paths, n_steps, 2)

        # Precompute forward rates for each step
        r_d_vec = np.empty(n_steps, dtype=np.float64)
        r_f_vec = np.empty(n_steps, dtype=np.float64)
        for step in range(n_steps):
            t = times[step]
            t_next = times[step + 1]
            df_d_t = float(self.domestic_discount_factor(t))
            df_d_next = float(self.domestic_discount_factor(t_next))
            df_f_t = float(self.foreign_discount_factor(t))
            df_f_next = float(self.foreign_discount_factor(t_next))
            r_d_vec[step] = -np.log(df_d_next / max(df_d_t, 1e-18)) / dt
            r_f_vec[step] = -np.log(df_f_next / max(df_f_t, 1e-18)) / dt

        v_paths, fx_spot = heston_simulate_paths_kernel(
            n_paths=n_paths,
            n_steps=n_steps,
            dt=dt,
            sqrt_dt=sqrt_dt,
            v0=self._v_0,
            spot_fx=self._spot_fx,
            kappa=self._kappa_ann,
            theta=self._theta_ann,
            sigma_v=self._sigma_v_ann,
            rho=self._rho,
            r_d_vec=r_d_vec,
            r_f_vec=r_f_vec,
            z_all=z_all,
        )

        return times, v_paths, x_dummy, fx_spot


def convert_rr_bf_to_strikes_and_vols(
    spot_fx: float,
    maturity_yrs: float,
    atm_vol_ann: float,
    rr_25_ann: float,
    bf_25_ann: float,
    rr_10_ann: float | None = None,
    bf_10_ann: float | None = None,
    domestic_rate_ann: float = 0.0,
    foreign_rate_ann: float = 0.0,
    discount_curve_domestic_yrs: np.ndarray | None = None,
    discount_factors_domestic: np.ndarray | None = None,
    discount_curve_foreign_yrs: np.ndarray | None = None,
    discount_factors_foreign: np.ndarray | None = None,
    delta_type: str = "forward",
    atm_convention: str = "atm_forward",
) -> dict[str, typing.Any]:
    """Convert ATM, Risk Reversal, and Butterfly option quotes to strikes and vols.

    Constructs 3-pillar (25-delta put, ATM, 25-delta call) or 5-pillar
    (including 10-delta options when provided) smile coordinates under the
    Garman-Kohlhagen / Black-76 framework.

    Args:
        spot_fx: Spot exchange rate S_0 (domestic per unit foreign).
        maturity_yrs: Option maturity horizon in years (T > 0).
        atm_vol_ann: ATM volatility (annualised decimal).
        rr_25_ann: 25-delta Risk Reversal quote (vol_25C - vol_25P).
        bf_25_ann: 25-delta Butterfly quote ((vol_25C + vol_25P)/2 - atm_vol).
        rr_10_ann: Optional 10-delta Risk Reversal quote.
        bf_10_ann: Optional 10-delta Butterfly quote.
        domestic_rate_ann: Constant domestic interest rate (annualised).
        foreign_rate_ann: Constant foreign interest rate (annualised).
        discount_curve_domestic_yrs: Optional domestic curve pillar tenors.
        discount_factors_domestic: Optional domestic discount factors.
        discount_curve_foreign_yrs: Optional foreign curve pillar tenors.
        discount_factors_foreign: Optional foreign discount factors.
        delta_type: Delta quotation convention: 'forward' (default) or 'spot'.
        atm_convention: ATM strike convention: 'atm_forward' (default, K=F)
            or 'dns'/'delta_neutral' (delta-neutral straddle).

    Returns:
        Dictionary containing:
        - ``"strikes"``: 1-D array of option strike prices sorted ascending.
        - ``"vols"``: 1-D array of implied volatilities (annualised decimals).
        - ``"deltas"``: 1-D array of option delta values.
        - ``"option_types"``: List of option types ('put' or 'call').
        - ``"market_prices"``: 1-D array of Garman-Kohlhagen option prices.
        - ``"forward"``: Forward FX rate F(0, T).
        - ``"df_domestic"``: Domestic discount factor P_d(0, T).
        - ``"df_foreign"``: Foreign discount factor P_f(0, T).

    Raises:
        ValueError: If spot_fx, maturity_yrs, or atm_vol_ann are non-positive,
            if delta_type or atm_convention is invalid, or if only one of
            10-delta quotes is provided.
    """
    if spot_fx <= 0.0:
        msg = f"spot_fx must be strictly positive, got {spot_fx}"
        raise ValueError(msg)
    if maturity_yrs <= 0.0:
        msg = f"maturity_yrs must be strictly positive, got {maturity_yrs}"
        raise ValueError(msg)
    if atm_vol_ann <= 0.0:
        msg = f"atm_vol_ann must be strictly positive, got {atm_vol_ann}"
        raise ValueError(msg)

    d_type = delta_type.strip().lower()
    if d_type not in ("forward", "spot"):
        msg = f"delta_type must be 'forward' or 'spot', got '{delta_type}'"
        raise ValueError(msg)

    a_conv = atm_convention.strip().lower()
    if a_conv not in ("atm_forward", "dns", "delta_neutral"):
        msg = (
            f"atm_convention must be 'atm_forward', 'dns', or 'delta_neutral', "
            f"got '{atm_convention}'"
        )
        raise ValueError(msg)

    has_10d = (rr_10_ann is not None) or (bf_10_ann is not None)
    if has_10d and (rr_10_ann is None or bf_10_ann is None):
        msg = "Both rr_10_ann and bf_10_ann must be provided together."
        raise ValueError(msg)

    def _get_df(
        curve_yrs: np.ndarray | None,
        dfs: np.ndarray | None,
        rate: float,
        t: float,
    ) -> float:
        if curve_yrs is not None and dfs is not None:
            log_dfs = np.log(np.maximum(dfs, 1e-18))
            interp_log = float(np.interp(float(t), curve_yrs, log_dfs))
            return float(np.exp(interp_log))
        return float(np.exp(-rate * t))

    df_d = _get_df(
        discount_curve_domestic_yrs,
        discount_factors_domestic,
        domestic_rate_ann,
        maturity_yrs,
    )
    df_f = _get_df(
        discount_curve_foreign_yrs,
        discount_factors_foreign,
        foreign_rate_ann,
        maturity_yrs,
    )
    forward = spot_fx * df_f / max(df_d, 1e-18)

    vol_c25 = atm_vol_ann + bf_25_ann + 0.5 * rr_25_ann
    vol_p25 = atm_vol_ann + bf_25_ann - 0.5 * rr_25_ann
    if vol_c25 <= 0.0 or vol_p25 <= 0.0:
        msg = (
            f"Resulting 25-delta volatilities must be positive "
            f"(vol_c25={vol_c25}, vol_p25={vol_p25})"
        )
        raise ValueError(msg)

    sqrt_t = np.sqrt(maturity_yrs)

    def _calc_k(delta_val: float, vol_val: float, is_call: bool) -> float:
        if d_type == "spot":
            p_val = float(
                np.clip(delta_val / max(df_f, 1e-18), 1e-12, 1.0 - 1e-12)
            )
        else:
            p_val = float(np.clip(delta_val, 1e-12, 1.0 - 1e-12))
        if is_call:
            d1_val = float(ndtri(p_val))
        else:
            d1_val = -float(ndtri(p_val))
        ln_f_over_k = (
            d1_val * vol_val * sqrt_t - 0.5 * (vol_val**2) * maturity_yrs
        )
        return float(forward * np.exp(-ln_f_over_k))

    k_c25 = _calc_k(0.25, vol_c25, True)
    k_p25 = _calc_k(0.25, vol_p25, False)

    if a_conv in ("dns", "delta_neutral"):
        k_atm = forward * np.exp(0.5 * (atm_vol_ann**2) * maturity_yrs)
    else:
        k_atm = forward

    if has_10d:
        assert rr_10_ann is not None and bf_10_ann is not None
        vol_c10 = atm_vol_ann + bf_10_ann + 0.5 * rr_10_ann
        vol_p10 = atm_vol_ann + bf_10_ann - 0.5 * rr_10_ann
        if vol_c10 <= 0.0 or vol_p10 <= 0.0:
            msg = (
                f"Resulting 10-delta volatilities must be positive "
                f"(vol_c10={vol_c10}, vol_p10={vol_p10})"
            )
            raise ValueError(msg)
        k_c10 = _calc_k(0.10, vol_c10, True)
        k_p10 = _calc_k(0.10, vol_p10, False)

        strikes = np.array(
            [k_p10, k_p25, k_atm, k_c25, k_c10], dtype=np.float64
        )
        vols = np.array(
            [vol_p10, vol_p25, atm_vol_ann, vol_c25, vol_c10],
            dtype=np.float64,
        )
        deltas = np.array([-0.10, -0.25, 0.50, 0.25, 0.10], dtype=np.float64)
        option_types = ["put", "put", "call", "call", "call"]
    else:
        strikes = np.array([k_p25, k_atm, k_c25], dtype=np.float64)
        vols = np.array([vol_p25, atm_vol_ann, vol_c25], dtype=np.float64)
        deltas = np.array([-0.25, 0.50, 0.25], dtype=np.float64)
        option_types = ["put", "call", "call"]

    mkt_prices = np.empty(len(strikes), dtype=np.float64)
    for i, (k_val, v_val, opt_type) in enumerate(
        zip(strikes, vols, option_types, strict=True)
    ):
        d1 = (
            np.log(forward / k_val) + 0.5 * (v_val**2) * maturity_yrs
        ) / (v_val * sqrt_t)
        d2 = d1 - v_val * sqrt_t
        if opt_type == "call":
            p = df_d * (forward * float(ndtr(d1)) - k_val * float(ndtr(d2)))
        else:
            p = df_d * (k_val * float(ndtr(-d2)) - forward * float(ndtr(-d1)))
        mkt_prices[i] = max(0.0, p)

    return {
        "strikes": strikes,
        "vols": vols,
        "deltas": deltas,
        "option_types": option_types,
        "market_prices": mkt_prices,
        "forward": forward,
        "df_domestic": df_d,
        "df_foreign": df_f,
    }


def malz_delta_smile(
    delta: float | np.ndarray,
    atm_vol_ann: float,
    rr_25_ann: float,
    bf_25_ann: float,
    rr_10_ann: float | None = None,
    bf_10_ann: float | None = None,
) -> float | np.ndarray:
    """Evaluate the Malz (1997) continuous volatility smile as a function of call delta.

    Computes implied volatility for call deltas in (0, 1) matching the ATM, 25-delta,
    and optional 10-delta Risk Reversal and Butterfly quotes.

    Args:
        delta: Call delta(s) in (0, 1). Scalar float or NumPy array.
        atm_vol_ann: ATM volatility (annualised decimal).
        rr_25_ann: 25-delta Risk Reversal (vol_25C - vol_25P).
        bf_25_ann: 25-delta Butterfly ((vol_25C + vol_25P)/2 - atm_vol).
        rr_10_ann: Optional 10-delta Risk Reversal (vol_10C - vol_10P).
        bf_10_ann: Optional 10-delta Butterfly ((vol_10C + vol_10P)/2 - atm_vol).

    Returns:
        Interpolated implied volatility (scalar or array).
    """
    is_scalar = np.isscalar(delta)
    d_arr = np.asarray(delta, dtype=np.float64)
    if np.any(d_arr <= 0.0) or np.any(d_arr >= 1.0):
        msg = (
            f"delta must be strictly within (0, 1), "
            f"got min={np.min(d_arr)}, max={np.max(d_arr)}"
        )
        raise ValueError(msg)
    if atm_vol_ann <= 0.0:
        raise ValueError(
            f"atm_vol_ann must be strictly positive, got {atm_vol_ann}"
        )

    x = d_arr - 0.5
    if rr_10_ann is None or bf_10_ann is None:
        res = atm_vol_ann - 2.0 * rr_25_ann * x + 16.0 * bf_25_ann * (x**2)
    else:
        a_odd_mat = np.array(
            [[-0.25, -0.25**3], [-0.40, -0.40**3]], dtype=np.float64
        )
        b_odd_vec = np.array(
            [0.5 * rr_25_ann, 0.5 * rr_10_ann], dtype=np.float64
        )
        a1, a3 = np.linalg.solve(a_odd_mat, b_odd_vec)

        a_even_mat = np.array(
            [[0.25**2, 0.25**4], [0.40**2, 0.40**4]], dtype=np.float64
        )
        b_even_vec = np.array([bf_25_ann, bf_10_ann], dtype=np.float64)
        a2, a4 = np.linalg.solve(a_even_mat, b_even_vec)

        res = (
            atm_vol_ann
            + a1 * x
            + a2 * (x**2)
            + a3 * (x**3)
            + a4 * (x**4)
        )

    return float(res) if is_scalar else res
