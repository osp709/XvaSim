"""Interest rate swaption and FX smile calibration routines."""

from __future__ import annotations

import typing

import numpy as np
from scipy.optimize import brentq

from ..models.fx.garman_kohlhagen import GarmanKohlhagenFXParams
from ..models.fx.heston import HestonFXModel, HestonFXParams
from ..models.ir.lgm import LGMParams
from .common import (
    _compute_h_function,
    _compute_zeta,
    _interpolate_discount_factor,
)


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
