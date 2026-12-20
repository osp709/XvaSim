"""Cross-Currency Swap (XCCY) pricing."""

from __future__ import annotations

import typing

import numpy as np

from ..models.base import FXModel
from ..models.fx.two_currency import TwoCurrencyFXModel
from ..qmc import RandomSequenceType
from .common import (
    PricingResult,
    SwapLegType,
    _generate_swap_schedule,
    _parse_swap_leg_type,
)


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
