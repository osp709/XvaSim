"""Single-name Credit Default Swap (CDS) pricing."""

from __future__ import annotations

import typing

import numpy as np
from scipy.stats import norm

from ..models.base import CreditModel, InterestRateModel
from ..models.credit.cir import CIRHazardRateParams
from ..models.ir.lgm import LGMParams
from ..qmc import RandomSequenceType, generate_normal_draws
from .common import (
    PricingResult,
    _generate_swap_schedule,
    _get_credit_model,
    _get_ir_model,
)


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
