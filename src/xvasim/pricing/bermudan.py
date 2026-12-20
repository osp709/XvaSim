"""Bermudan swaption pricing: LGM backward induction and cross-fitted LSM."""

from __future__ import annotations

import itertools
import typing

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.stats import norm

from ..models.base import InterestRateModel
from ..models.ir.lgm import LGMModel, LGMParams
from ..qmc import RandomSequenceType
from .common import PricingResult, _first_sign_change, _get_ir_model
from .ir import _lgm_state_moments


def _bermudan_payment_schedule(
    exercise_times_yrs: np.ndarray,
    swap_maturity_yrs: float,
    pay_freq_yrs: float,
) -> np.ndarray:
    """Build the co-terminal fixed-leg payment schedule of a Bermudan swap.

    The schedule starts one payment period after the first exercise date and
    runs to the swap maturity at ``pay_freq_yrs`` intervals (the final date is
    snapped exactly onto ``swap_maturity_yrs``).
    """
    start = float(exercise_times_yrs[0])
    n_periods = max(round((swap_maturity_yrs - start) / pay_freq_yrs), 1)
    schedule = start + pay_freq_yrs * np.arange(1, n_periods + 1, dtype=np.float64)
    schedule[-1] = swap_maturity_yrs
    return np.asarray(schedule, dtype=np.float64)


def _validate_bermudan_inputs(
    exercise_times_yrs: typing.Sequence[float] | np.ndarray,
    swap_maturity_yrs: float,
    pay_freq_yrs: float,
) -> np.ndarray:
    """Validate and normalise the Bermudan exercise / schedule inputs."""
    exercise_times = np.asarray(exercise_times_yrs, dtype=np.float64)
    if exercise_times.ndim != 1 or exercise_times.size == 0:
        msg = "exercise_times_yrs must be a non-empty 1-D sequence of dates."
        raise ValueError(msg)
    if np.any(np.diff(exercise_times) <= 0.0):
        msg = "exercise_times_yrs must be strictly increasing."
        raise ValueError(msg)
    if float(exercise_times[0]) <= 0.0:
        msg = "exercise_times_yrs must all be strictly positive."
        raise ValueError(msg)
    if swap_maturity_yrs <= float(exercise_times[-1]):
        msg = "swap_maturity_yrs must be strictly after the final exercise date."
        raise ValueError(msg)
    if pay_freq_yrs <= 0.0:
        msg = "pay_freq_yrs must be strictly positive."
        raise ValueError(msg)
    return exercise_times


def _lgm_forward_measure_drift(
    ir_model: LGMModel,
    start_yrs: float,
    end_yrs: float,
    forward_maturity_yrs: float,
) -> float:
    r"""Deterministic drift of the LGM state under a rolling T-forward measure.

    Over one exercise interval :math:`[T_i, T_{i+1}]` the LGM state follows

    .. math::
        dx = \bigl(-\kappa x + \gamma(s)\bigr)\,ds + \sigma(s)\,dW^{T_{i+1}},
        \qquad
        \gamma(s) = -\,\sigma(s)^2\bigl(H(T_{i+1}) - H(s)\bigr),

    under the :math:`T_{i+1}`-forward measure (numeraire :math:`P(\cdot,
    T_{i+1})`). This function returns the induced deterministic drift

    .. math::
        \int_{T_i}^{T_{i+1}} e^{-\kappa (T_{i+1}-s)} \gamma(s)\,ds .
    """
    start = start_yrs
    end = end_yrs
    if end <= start:
        return 0.0
    kappa = ir_model.kappa_ann
    grid = np.linspace(start, end, 601)
    sigma = np.asarray(
        [ir_model.sigma_at(float(s)) for s in grid], dtype=np.float64
    )
    h_forward = float(ir_model.h_function(forward_maturity_yrs))
    h_vals = np.asarray(ir_model.h_function(grid), dtype=np.float64)
    gamma = -(sigma**2) * (h_forward - h_vals)
    return float(np.trapezoid(np.exp(-kappa * (end - grid)) * gamma, grid))


def _lgm_bermudan_benchmark(
    ir_model: LGMModel,
    exercise_times: np.ndarray,
    payment_times: np.ndarray,
    fixed_rate_ann: float,
    notional: float,
    is_payer: bool,
    n_grid: int,
    n_quad: int,
) -> PricingResult:
    r"""Exact LGM Bermudan swaption price via state-space backward induction.

    On each exercise date :math:`T_i` the value function is a function of the
    Markovian LGM state :math:`x(T_i)`. Backward induction propagates

    .. math::
        G_i(x) = \max\Bigl(\text{exercise}_i(x),\;
        P(T_i,T_{i+1})(x)\,\mathbb{E}^{T_{i+1}}\!\bigl[G_{i+1}(x(T_{i+1}))
        \,\big|\, x\bigr]\Bigr)

    using the exact Gaussian transition of the state under the rolling
    :math:`T_{i+1}`-forward measure (Gauss-Hermite quadrature) and the
    closed-form LGM bond prices. The continuation value is a Gaussian
    smoother of the (kinked) next-step value, hence smooth; the final
    expectation at :math:`T_1` is integrated with a kink-aware
    Gauss-Legendre split around the exercise boundary.
    """
    kappa = ir_model.kappa_ann
    ex = np.asarray(exercise_times, dtype=np.float64)
    pay = np.asarray(payment_times, dtype=np.float64)
    t_final = float(pay[-1])
    accrual_grid = np.concatenate(([float(ex[0])], pay))
    tau = np.diff(accrual_grid)
    n_exercise = ex.size

    quad_nodes, quad_weights = hermgauss(n_quad)
    quad_nodes = quad_nodes * np.sqrt(2.0)
    quad_weights = quad_weights / np.sqrt(np.pi)

    var_max = max(
        [ir_model.zeta(float(t)) for t in ex] + [1e-30]
    )
    half_width = 14.0 * np.sqrt(var_max)
    x_grid = np.linspace(-half_width, half_width, n_grid)

    def swap_value(time_yrs: float, x: np.ndarray) -> np.ndarray:
        active = np.where(pay > time_yrs + 1e-12)[0]
        annuity = np.zeros_like(x)
        for j in active:
            annuity += tau[j] * ir_model.zero_coupon_bond(
                time_yrs, float(pay[j]), x
            )
        bond_final = ir_model.zero_coupon_bond(time_yrs, t_final, x)
        value = (1.0 - bond_final) - fixed_rate_ann * annuity
        return value if is_payer else -value

    def continuation(
        time_yrs: float,
        x: np.ndarray,
        next_time_yrs: float,
        next_spline: CubicSpline,
    ) -> np.ndarray:
        delta = next_time_yrs - time_yrs
        drift = _lgm_forward_measure_drift(
            ir_model, time_yrs, next_time_yrs, next_time_yrs
        )
        cond_var = max(
            ir_model.zeta(next_time_yrs)
            - np.exp(-2.0 * kappa * delta) * ir_model.zeta(time_yrs),
            0.0,
        )
        base = x * np.exp(-kappa * delta) + drift
        smoothed = np.zeros_like(x)
        for node, weight in zip(quad_nodes, quad_weights, strict=True):
            smoothed += weight * next_spline(base + np.sqrt(cond_var) * node)
        interval_bond = ir_model.zero_coupon_bond(time_yrs, next_time_yrs, x)
        return interval_bond * smoothed

    nxt_spline: CubicSpline | None = None
    value_splines: list[CubicSpline] = []
    exercise_boundary = np.full(n_exercise, np.nan, dtype=np.float64)
    for i in range(n_exercise - 1, -1, -1):
        t_i = float(ex[i])
        swap_grid = swap_value(t_i, x_grid)
        exercise = np.maximum(swap_grid, 0.0)
        if nxt_spline is None:
            value_grid = exercise
            exercise_boundary[i] = _first_sign_change(swap_grid, x_grid)
        else:
            cont_grid = continuation(t_i, x_grid, float(ex[i + 1]), nxt_spline)
            value_grid = np.maximum(exercise, cont_grid)
            exercise_boundary[i] = _first_sign_change(
                swap_grid - cont_grid, x_grid
            )
        nxt_spline = CubicSpline(x_grid, value_grid, extrapolate=True)
        value_splines.insert(0, nxt_spline)

    t_first = float(ex[0])
    var_x, var_i, cov_ix, psi2 = _lgm_state_moments(ir_model, t_first)
    slope = cov_ix / var_x if var_x > 0.0 else 0.0
    cond_var_first = max(var_i - slope * cov_ix, 0.0)
    p_first = float(ir_model.interpolate_discount_factor(t_first))
    sigma_first = np.sqrt(var_x) if var_x > 0.0 else 1.0

    def value_first(x: np.ndarray) -> np.ndarray:
        exercise = np.maximum(swap_value(t_first, x), 0.0)
        if n_exercise == 1:
            return exercise
        cont = continuation(t_first, x, float(ex[1]), value_splines[1])
        return np.maximum(exercise, cont)

    def integrand(x: np.ndarray) -> np.ndarray:
        density = norm.pdf(x, loc=0.0, scale=sigma_first)
        disc_given_x = p_first * np.exp(
            -slope * x + 0.5 * cond_var_first - 0.5 * psi2
        )
        return density * disc_given_x * value_first(x)

    breaks = [float(x_grid[0])]
    boundary_first = float(exercise_boundary[0])
    if np.isfinite(boundary_first) and x_grid[0] < boundary_first < x_grid[-1]:
        breaks.append(boundary_first)
    breaks.append(float(x_grid[-1]))

    gl_nodes, gl_weights = leggauss(90)
    total = 0.0
    for left, right in itertools.pairwise(breaks):
        mid = 0.5 * (left + right)
        half = 0.5 * (right - left)
        points = mid + half * gl_nodes
        total += half * float(np.sum(gl_weights * integrand(points)))

    return PricingResult(
        price=notional * total,
        exercise_times_yrs=ex,
        exercise_boundary_state=exercise_boundary,
        payment_times_yrs=pay,
        is_payer=is_payer,
    )


def _lsm_design(
    state: np.ndarray, swap_i: np.ndarray
) -> np.ndarray:
    """Quadratic least-squares design matrix in the state and swap value."""
    return np.column_stack(
        (np.ones_like(swap_i), swap_i, swap_i**2, state, state**2)
    )


def _lsm_fit_policy(
    swap_values: np.ndarray,
    state_paths: np.ndarray,
    df_paths: np.ndarray,
    ex_idx: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Fit Longstaff-Schwartz exercise policy on a set of Monte Carlo paths.

    Returns one ``(coefficients, scales)`` pair per exercise date (``None``
    when no continuation regression could be formed). The regression target is
    the path-wise future cashflow discounted back to the current exercise date.
    """
    n_paths, n_exercise = swap_values.shape
    cashflow = np.zeros(n_paths, dtype=np.float64)
    cash_idx = np.full(n_paths, -1, dtype=int)
    last = n_exercise - 1
    immediate_last = swap_values[:, last] > 0.0
    cashflow[immediate_last] = swap_values[immediate_last, last]
    cash_idx[immediate_last] = ex_idx[last]

    policy: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_exercise
    for i in range(n_exercise - 2, -1, -1):
        immediate = np.where(swap_values[:, i] > 0.0)[0]
        cont = np.zeros(immediate.size, dtype=np.float64)
        if immediate.size and bool((cash_idx[immediate] >= 0).any()):
            has_future = cash_idx[immediate] >= 0
            sel = immediate[has_future]
            disc = df_paths[sel, cash_idx[sel]] / df_paths[sel, ex_idx[i]]
            target = cashflow[sel] * disc
            design = _lsm_design(state_paths[sel, ex_idx[i]], swap_values[sel, i])
            # Scale (but do not centre) columns to improve conditioning while
            # preserving an intercept.
            scale = design.std(axis=0)
            scale = np.where(scale < 1e-300, 1.0, scale)
            scaled = design / scale
            coeff, *_ = np.linalg.lstsq(scaled, target, rcond=None)
            policy[i] = (coeff, scale)
            cont[has_future] = scaled @ coeff
        exercise_now = immediate[swap_values[immediate, i] > cont]
        cashflow[exercise_now] = swap_values[exercise_now, i]
        cash_idx[exercise_now] = ex_idx[i]
    return policy


def _lsm_value_policy(
    swap_values: np.ndarray,
    state_paths: np.ndarray,
    df_paths: np.ndarray,
    ex_idx: np.ndarray,
    policy: list[tuple[np.ndarray, np.ndarray] | None],
    notional: float,
) -> np.ndarray:
    """Value a fitted exercise policy on an independent set of paths.

    Returns the path-wise discounted cashflows (a valid lower-bound estimator
    of the Bermudan value).
    """
    n_paths, n_exercise = swap_values.shape
    cashflow = np.zeros(n_paths, dtype=np.float64)
    cash_idx = np.full(n_paths, -1, dtype=int)
    last = n_exercise - 1
    immediate_last = swap_values[:, last] > 0.0
    cashflow[immediate_last] = swap_values[immediate_last, last]
    cash_idx[immediate_last] = ex_idx[last]

    for i in range(n_exercise - 2, -1, -1):
        immediate = np.where(swap_values[:, i] > 0.0)[0]
        if immediate.size == 0:
            continue
        entry = policy[i]
        if entry is None:
            cont = np.zeros(immediate.size, dtype=np.float64)
        else:
            coeff, scale = entry
            design = _lsm_design(
                state_paths[immediate, ex_idx[i]], swap_values[immediate, i]
            )
            cont = (design / scale) @ coeff
        exercise_now = immediate[swap_values[immediate, i] > cont]
        cashflow[exercise_now] = swap_values[exercise_now, i]
        cash_idx[exercise_now] = ex_idx[i]

    alive = cash_idx >= 0
    pv = np.zeros(n_paths, dtype=np.float64)
    rows = np.arange(n_paths)[alive]
    pv[alive] = cashflow[alive] * df_paths[rows, cash_idx[alive]] * notional
    return pv


def _bermudan_lsm_price(
    ir_model: InterestRateModel,
    exercise_times: np.ndarray,
    payment_times: np.ndarray,
    fixed_rate_ann: float,
    notional: float,
    is_payer: bool,
    n_paths: int,
    n_steps_per_year: int,
    seed: int | None,
    random_type: RandomSequenceType | str,
    scramble: bool,
) -> PricingResult:
    """Longstaff-Schwartz least-squares Monte Carlo Bermudan swaption price.

    Model-agnostic: it only relies on the model's ``simulate_paths``,
    ``discount_path`` and ``zero_coupon_bond`` interfaces. To avoid the
    in-sample look-ahead bias of least-squares Monte Carlo, the continuation
    policy is regressed on the first half of the paths and the resulting
    stopping rule is then valued on the (independent) second half. The
    reported price is therefore a genuine lower bound (the true price uses the
    optimal stopping rule).
    """
    ex = np.asarray(exercise_times, dtype=np.float64)
    pay = np.asarray(payment_times, dtype=np.float64)
    t_final = float(pay[-1])
    accrual_grid = np.concatenate(([float(ex[0])], pay))
    tau = np.diff(accrual_grid)
    n_exercise = ex.size

    n_steps = max(int(np.ceil(t_final * n_steps_per_year)), 2)
    sim_times = np.linspace(0.0, t_final, n_steps + 1)
    x_paths = ir_model.simulate_paths(
        times=sim_times,
        n_paths=n_paths,
        random_type=random_type,
        seed=seed,
        scramble=scramble,
    )
    df_paths = ir_model.discount_path(sim_times, x_paths)
    ex_idx = np.array(
        [int(np.argmin(np.abs(sim_times - float(t)))) for t in ex], dtype=int
    )

    swap_val = np.empty((n_paths, n_exercise), dtype=np.float64)
    for i in range(n_exercise):
        t_i = float(ex[i])
        state = x_paths[:, ex_idx[i]]
        active = np.where(pay > t_i + 1e-12)[0]
        annuity = np.zeros(n_paths, dtype=np.float64)
        for j in active:
            annuity += tau[j] * ir_model.zero_coupon_bond(
                t_i, float(pay[j]), state
            )
        bond_final = ir_model.zero_coupon_bond(t_i, t_final, state)
        value = (1.0 - bond_final) - fixed_rate_ann * annuity
        swap_val[:, i] = value if is_payer else -value

    n_train = max(n_paths // 2, 1)
    train = slice(0, n_train)
    test = slice(n_train, n_paths)
    # Cross-fitting: fit the stopping policy on each half and value it on the
    # other, then pool the (independent) out-of-sample cashflows. This avoids
    # the look-ahead bias of in-sample least-squares Monte Carlo while still
    # using every path for valuation.
    policy_train = _lsm_fit_policy(
        swap_val[train], x_paths[train], df_paths[train], ex_idx
    )
    policy_test = _lsm_fit_policy(
        swap_val[test], x_paths[test], df_paths[test], ex_idx
    )
    pv_test = _lsm_value_policy(
        swap_val[test], x_paths[test], df_paths[test], ex_idx, policy_train,
        notional,
    )
    pv_train = _lsm_value_policy(
        swap_val[train], x_paths[train], df_paths[train], ex_idx, policy_test,
        notional,
    )
    pv = np.concatenate((pv_train, pv_test))
    price = float(np.mean(pv))
    std_error = float(np.std(pv, ddof=1) / np.sqrt(pv.size))
    return PricingResult(
        price=price,
        std_error=std_error,
        is_payer=is_payer,
        exercise_times_yrs=ex,
        payment_times_yrs=pay,
    )


def benchmark_price_bermudan_swaption(
    model: InterestRateModel | LGMParams,
    exercise_times_yrs: typing.Sequence[float] | np.ndarray,
    swap_maturity_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    is_payer: bool = True,
    n_grid: int = 4001,
    n_quad: int = 80,
) -> PricingResult:
    r"""Analytical benchmark pricing for a co-terminal Bermudan swaption.

    The swaption may be exercised on any date in ``exercise_times_yrs`` into a
    receiver/payer swap whose fixed leg pays at ``pay_freq_yrs`` intervals up
    to ``swap_maturity_yrs`` (all exercises are co-terminal). The price is
    computed exactly under an LGM model by state-space backward induction (see
    :func:`_lgm_bermudan_benchmark`); a single exercise date reduces to the
    European swaption.

    Args:
        model: An :class:`~xvasim.models.ir.lgm.LGMModel` or
            :class:`~xvasim.models.ir.lgm.LGMParams`.
        exercise_times_yrs: Strictly increasing exercise dates in years.
        swap_maturity_yrs: Final maturity of the underlying swap.
        fixed_rate_ann: Annualised fixed rate of the underlying swap.
        pay_freq_yrs: Fixed-leg payment frequency in years (default: 0.5).
        notional: Notional amount (default: 1.0).
        is_payer: True for a payer swaption, False for a receiver swaption.
        n_grid: Number of state-grid nodes for the backward induction.
        n_quad: Gauss-Hermite nodes per continuation quadrature.

    Returns:
        :class:`PricingResult` containing ``price``, ``exercise_times_yrs``,
        ``exercise_boundary_state`` (critical state per exercise date),
        ``payment_times_yrs`` and ``is_payer``.

    Raises:
        ValueError: If the inputs are invalid or the model is not LGM.
    """
    ir_model = _get_ir_model(model)
    if not isinstance(ir_model, LGMModel):
        msg = (
            "benchmark_price_bermudan_swaption currently supports LGM models "
            "(or LGMParams); use price_bermudan_swaption for Monte Carlo "
            "pricing instead."
        )
        raise ValueError(msg)
    ex = _validate_bermudan_inputs(
        exercise_times_yrs, swap_maturity_yrs, pay_freq_yrs
    )
    pay = _bermudan_payment_schedule(ex, swap_maturity_yrs, pay_freq_yrs)
    return _lgm_bermudan_benchmark(
        ir_model,
        ex,
        pay,
        fixed_rate_ann,
        notional,
        is_payer,
        n_grid,
        n_quad,
    )


def price_bermudan_swaption(
    model: InterestRateModel | LGMParams,
    exercise_times_yrs: typing.Sequence[float] | np.ndarray,
    swap_maturity_yrs: float,
    fixed_rate_ann: float,
    pay_freq_yrs: float = 0.5,
    notional: float = 1.0,
    is_payer: bool = True,
    n_paths: int | None = 10_000,
    n_steps_per_year: int = 20,
    seed: int | None = None,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    n_grid: int = 4001,
    n_quad: int = 80,
) -> PricingResult:
    r"""Price a co-terminal Bermudan swaption under any interest rate model.

    The holder may exercise on any date in ``exercise_times_yrs`` into a
    payer/receiver swap paying at ``pay_freq_yrs`` intervals up to
    ``swap_maturity_yrs``. Pricing is by Longstaff-Schwartz least-squares
    Monte Carlo. For LGM models the result also carries the exact analytical
    benchmark (:func:`benchmark_price_bermudan_swaption`) as
    ``analytical_benchmark_price``.

    Args:
        model: An instantiated :class:`~xvasim.models.base.InterestRateModel`
            or an :class:`~xvasim.models.ir.lgm.LGMParams` parameter dataclass.
        exercise_times_yrs: Strictly increasing exercise dates in years.
        swap_maturity_yrs: Final maturity of the underlying swap.
        fixed_rate_ann: Annualised fixed rate of the underlying swap.
        pay_freq_yrs: Fixed-leg payment frequency in years (default: 0.5).
        notional: Notional amount (default: 1.0).
        is_payer: True for a payer swaption, False for a receiver swaption.
        n_paths: Number of Monte Carlo paths (default: 10,000). If None,
            returns the exact analytical price (LGM models only).
        n_steps_per_year: Simulation steps per year (for Monte Carlo).
        seed: Random seed for the Monte Carlo simulation.
        random_type: Random sequence generator type (:class:`RandomSequenceType`
            or str).
        scramble: If True, applies scrambling to QMC sequences.
        n_grid: State-grid nodes for the analytical benchmark.
        n_quad: Gauss-Hermite nodes for the analytical benchmark.

    Returns:
        :class:`PricingResult` containing ``price``, ``std_error``,
        ``exercise_times_yrs``, ``payment_times_yrs``, ``is_payer`` and (for
        LGM models) ``analytical_benchmark_price``.

    Raises:
        ValueError: If the inputs are invalid (or ``n_paths`` is None for a
            non-LGM model).
    """
    ir_model = _get_ir_model(model)
    ex = _validate_bermudan_inputs(
        exercise_times_yrs, swap_maturity_yrs, pay_freq_yrs
    )
    pay = _bermudan_payment_schedule(ex, swap_maturity_yrs, pay_freq_yrs)
    is_lgm = isinstance(ir_model, LGMModel)

    if n_paths is None:
        if not is_lgm:
            msg = (
                "Analytical Bermudan pricing currently supports LGM models "
                "(or LGMParams); pass n_paths to use Monte Carlo pricing "
                "instead."
            )
            raise ValueError(msg)
        return _lgm_bermudan_benchmark(
            ir_model,
            ex,
            pay,
            fixed_rate_ann,
            notional,
            is_payer,
            n_grid,
            n_quad,
        )

    result = _bermudan_lsm_price(
        ir_model,
        ex,
        pay,
        fixed_rate_ann,
        notional,
        is_payer,
        n_paths,
        n_steps_per_year,
        seed,
        random_type,
        scramble,
    )
    if is_lgm:
        benchmark = _lgm_bermudan_benchmark(
            ir_model,
            ex,
            pay,
            fixed_rate_ann,
            notional,
            is_payer,
            n_grid,
            n_quad,
        )
        result["analytical_benchmark_price"] = float(benchmark["price"])
    return result
