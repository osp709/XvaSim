"""Single-currency IR derivative pricing (IRS, FRA, Swaption, Cap/Floor, STIR)."""

from __future__ import annotations

import itertools
import typing

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.stats import norm

from ..models.base import InterestRateModel
from ..models.ir.lgm import LGMModel, LGMParams
from ..qmc import RandomSequenceType
from .common import (
    PricingResult,
    _first_sign_change,
    _generate_swap_schedule,
    _get_ir_model,
)

# ---------------------------------------------------------------------------
# Interest Rate Swap (IRS)
# ---------------------------------------------------------------------------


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
# Forward Rate Agreement (FRA)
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


# ---------------------------------------------------------------------------
# European Swaption
# ---------------------------------------------------------------------------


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
# Interest Rate Cap & Floor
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
# STIR Interest Rate Future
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
