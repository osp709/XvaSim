"""Inflation swap (ZCIS, YoY) and European CPI option pricing."""

from __future__ import annotations

import typing

import numpy as np
from scipy.stats import norm

from ..models.base import InflationModel, InterestRateModel
from ..models.inflation.black_inflation import BlackInflationModel
from ..models.inflation.jarrow_yildirim import JarrowYildirimModel
from ..models.ir.hull_white import HullWhite1FModel
from ..models.ir.lgm import LGMModel
from ..qmc import RandomSequenceType
from .common import OptionType, PricingResult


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
