"""Foreign exchange forward, European option, and binary option pricing."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..models.base import FXModel
from ..models.fx.garman_kohlhagen import GarmanKohlhagenFXParams
from ..models.fx.heston import HestonFXParams
from ..models.fx.two_currency import TwoCurrencyFXModel
from ..qmc import RandomSequenceType
from .common import (
    OptionType,
    PricingResult,
    _resolve_fx_model,
    _resolve_option_type,
    _resolve_payoff_type,
)


def benchmark_price_foreign_exchange_forward(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    """Analytical benchmark pricing for currency forwards via Covered Interest Parity.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Forward strike (domestic per foreign).
        maturity_yrs: Maturity in years.
        notional: Notional amount in foreign currency.
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` with ``"price"``, ``"forward_fx"``, ``"domestic_df"``,
        and ``"foreign_df"``.
    """
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        df_d = float(
            fx_model.domestic_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        df_f = float(
            fx_model.foreign_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        spot = fx_model.spot_fx
    elif hasattr(fx_model, "domestic_discount_factor") and hasattr(
        fx_model, "foreign_discount_factor"
    ):
        df_d = float(fx_model.domestic_discount_factor(maturity_yrs))
        df_f = float(fx_model.foreign_discount_factor(maturity_yrs))
        spot = float(getattr(fx_model, "spot_fx", 1.0))
    else:
        df_d = 1.0
        df_f = 1.0
        spot = float(getattr(fx_model, "spot_fx", 1.0))

    fwd_fx = spot * (df_f / max(df_d, 1e-18))
    price = notional * (fwd_fx - strike) * df_d
    return PricingResult(
        price=price,
        forward_fx=fwd_fx,
        domestic_df=df_d,
        foreign_df=df_f,
    )


def price_foreign_exchange_forward(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: int | None = 42,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    """Price a currency forward via Monte Carlo under any modular FX model.

    The forward buyer receives ``N × (S(T) − K)`` at maturity *T*, discounted
    to today using the domestic bank account.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Forward strike (domestic per foreign).
        maturity_yrs: Maturity in years.
        notional: Notional amount in foreign currency.
        n_paths: Number of Monte Carlo paths.
        n_steps: Number of simulation time steps.
        seed: Random seed (``None`` for non-deterministic).
        random_type: Sequence type (:class:`RandomSequenceType` or str).
        scramble: If True, applies scrambling to QMC sequences.
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` with keys:

        - ``"price"`` — MC forward value (domestic currency).
        - ``"std_error"`` — standard error of the MC estimate.
        - ``"analytical_benchmark_price"`` — exact analytical benchmark price.
        - ``"fx_terminal"`` — 1-D array of terminal FX rates.
    """
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        times, x_dom, _x_for, fx_paths = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        s_t = fx_paths[:, -1]
        dom_df = fx_model.domestic_ir_model.discount_path(times, x_dom)
        df_t = dom_df[:, -1]
    else:
        sim_res = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        fx_paths = sim_res[-1] if isinstance(sim_res, tuple) else sim_res
        s_t = fx_paths[:, -1]
        if hasattr(fx_model, "domestic_discount_factor"):
            df_val = float(fx_model.domestic_discount_factor(maturity_yrs))
            df_t = np.full(n_paths, df_val, dtype=np.float64)
        else:
            df_t = np.ones(n_paths, dtype=np.float64)

    payoff = notional * (s_t - strike) * df_t
    price = float(np.mean(payoff))
    std_error = float(np.std(payoff) / np.sqrt(n_paths))

    ana_res = benchmark_price_foreign_exchange_forward(
        model=fx_model,
        strike=strike,
        maturity_yrs=maturity_yrs,
        notional=notional,
    )

    return PricingResult(
        price=price,
        std_error=std_error,
        analytical_benchmark_price=ana_res["price"],
        fx_terminal=s_t,
    )


def benchmark_price_foreign_exchange_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Analytical benchmark pricing for European currency options.

    Supports analytical closed-form evaluation under any FX model with analytical
    pricing capabilities (e.g. Garman-Kohlhagen, Heston semi-analytical, or
    Two-Currency lognormal spot diffusion).

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional in foreign currency.
        option_type: :class:`OptionType` member or string (``'call'`` / ``'put'``).
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` containing benchmark ``"price"`` and diagnostics.
    """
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
    fx_model = _resolve_fx_model(model=model, params=params)

    if hasattr(fx_model, "closed_form_option_price"):
        opt_str = (
            resolved.value
            if isinstance(resolved, OptionType)
            else str(resolved).lower()
        )
        res_val = fx_model.closed_form_option_price(
            strike=strike,
            maturity_yrs=maturity_yrs,
            option_type=opt_str,
            notional=notional,
        )
        return PricingResult(price=float(res_val))

    if isinstance(fx_model, TwoCurrencyFXModel):
        df_d = float(
            fx_model.domestic_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        df_f = float(
            fx_model.foreign_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        spot = fx_model.spot_fx
        vol = fx_model.fx_vol_ann

        fwd_fx = spot * (df_f / max(df_d, 1e-18))
        total_std = vol * np.sqrt(maturity_yrs)
        if total_std < 1e-12:
            intrinsic = (
                max(fwd_fx - strike, 0.0) if is_call else max(strike - fwd_fx, 0.0)
            )
            return PricingResult(
                price=notional * df_d * intrinsic,
                forward_fx=fwd_fx,
            )

        d1 = (np.log(fwd_fx / strike) + 0.5 * vol * vol * maturity_yrs) / total_std
        d2 = d1 - total_std
        if is_call:
            pv = (
                notional
                * df_d
                * (fwd_fx * float(norm.cdf(d1)) - strike * float(norm.cdf(d2)))
            )
        else:
            pv = (
                notional
                * df_d
                * (strike * float(norm.cdf(-d2)) - fwd_fx * float(norm.cdf(-d1)))
            )

        return PricingResult(price=pv, forward_fx=fwd_fx)

    msg = f"Analytical benchmark not supported for {type(fx_model).__name__}"
    raise TypeError(msg)


def price_foreign_exchange_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: int | None = 42,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Price a European currency option via Monte Carlo under any modular FX model.

    Payoffs:

    - **Call**: :math:`N \times \max(S(T) - K,\; 0)`
    - **Put**: :math:`N \times \max(K - S(T),\; 0)`

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional in foreign currency.
        option_type: :class:`OptionType` member or equivalent string
            (``"call"`` / ``"put"``). Strings are accepted for
            backwards compatibility and are resolved case-insensitively.
        n_paths: Number of Monte Carlo paths.
        n_steps: Number of simulation time steps.
        seed: Random seed.
        random_type: Random sequence type (:class:`RandomSequenceType` or str).
        scramble: If True, applies scrambling to QMC sequences.
        params: Alternative to *model*: a supported parameter dataclass or params dict.

    Returns:
        :class:`PricingResult` with keys:

        - ``"price"`` — MC option premium (domestic currency).
        - ``"std_error"`` — standard error of the MC estimate.
        - ``"analytical_benchmark_price"`` — exact analytical benchmark price.
        - ``"fx_terminal"`` — 1-D array of terminal FX rates.

    Raises:
        ValueError: If *option_type* is not a valid
            :class:`OptionType` member or recognised string.
    """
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

    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        times, x_dom, _x_for, fx_paths = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        s_t = fx_paths[:, -1]
        dom_df = fx_model.domestic_ir_model.discount_path(times, x_dom)
        df_t = dom_df[:, -1]
    else:
        sim_res = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        fx_paths = sim_res[-1] if isinstance(sim_res, tuple) else sim_res
        s_t = fx_paths[:, -1]
        if hasattr(fx_model, "domestic_discount_factor"):
            df_val = float(fx_model.domestic_discount_factor(maturity_yrs))
            df_t = np.full(n_paths, df_val, dtype=np.float64)
        else:
            df_t = np.ones(n_paths, dtype=np.float64)

    if resolved is OptionType.CALL:
        intrinsic = np.maximum(s_t - strike, 0.0)
    else:
        intrinsic = np.maximum(strike - s_t, 0.0)

    payoff = notional * intrinsic * df_t
    price = float(np.mean(payoff))
    std_error = float(np.std(payoff) / np.sqrt(n_paths))

    try:
        ana_res = benchmark_price_foreign_exchange_option(
            model=fx_model,
            strike=strike,
            maturity_yrs=maturity_yrs,
            notional=notional,
            option_type=resolved,
        )
        ana_price: float | None = ana_res["price"]
    except (TypeError, NotImplementedError):
        ana_price = None

    res_dict: dict[str, float | np.ndarray] = {
        "price": price,
        "std_error": std_error,
        "fx_terminal": s_t,
    }
    if ana_price is not None:
        res_dict["analytical_benchmark_price"] = ana_price

    return PricingResult(res_dict)


def benchmark_price_digital_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    payoff_type: str = "cash",
    cash_amount: float = 1.0,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Analytical benchmark pricing for a binary (digital) FX option.

    Supported payoff types:

    - **cash** (cash-or-nothing): pays :math:`N \times \texttt{cash\_amount}`
      in domestic currency when the option terminates in the money.
    - **asset** (asset-or-nothing): delivers :math:`N \times S(T)` in
      domestic currency when the option terminates in the money.

    Under the lognormal (Garman-Kohlhagen / single-factor Two-Currency)
    model the binary prices are

    .. math::
        V_{cash}  = N\,c\,P_d(0,T)\,\Phi(\omega d_2)
        V_{asset} = N\,P_d(0,T)\,F(0,T)\,\Phi(\omega d_1)

    with :math:`\omega = +1` for calls and :math:`-1` for puts, forward
    :math:`F(0,T) = S_0 P_f(0,T)/P_d(0,T)` and
    :math:`d_{1,2} = \bigl(\ln(F/K) \pm \tfrac{1}{2}\sigma^2 T\bigr)/(\sigma\sqrt{T})`.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter
            dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional (for cash binaries, number of units of
            ``cash_amount``; for asset binaries, notional in foreign currency).
        option_type: :class:`OptionType` member or string (``'call'`` /
            ``'put'``).
        payoff_type: Either ``'cash'`` (cash-or-nothing) or ``'asset'``
            (asset-or-nothing).
        cash_amount: Fixed cash payout per notional unit paid at expiry of a
            cash-or-nothing binary.
        params: Alternative to *model*: a supported parameter dataclass.

    Returns:
        :class:`PricingResult` containing ``price`` and diagnostics
        (``forward_fx``, ``d1``, ``d2``).

    Raises:
        TypeError: If the resolved model has no analytical binary format.
        ValueError: If *payoff_type* or *option_type* is invalid.
    """
    is_call = _resolve_option_type(option_type)
    is_cash = _resolve_payoff_type(payoff_type)
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        df_d = float(
            fx_model.domestic_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        df_f = float(
            fx_model.foreign_ir_model.interpolate_discount_factor(maturity_yrs)
        )
        fwd_fx = fx_model.spot_fx * (df_f / max(df_d, 1e-18))
        vol = fx_model.fx_vol_ann
    elif hasattr(fx_model, "forward_rate") and hasattr(
        fx_model, "domestic_discount_factor"
    ) and hasattr(fx_model, "fx_vol_ann"):
        df_d = float(fx_model.domestic_discount_factor(maturity_yrs))
        fwd_fx = float(fx_model.forward_rate(maturity_yrs))
        vol = float(fx_model.fx_vol_ann)
    else:
        msg = (
            f"Analytical digital benchmark not supported for "
            f"{type(fx_model).__name__}"
        )
        raise TypeError(msg)

    total_std = vol * np.sqrt(maturity_yrs)
    if total_std < 1e-12:
        exercised = float(fwd_fx > strike) if is_call else float(fwd_fx < strike)
        if exercised < 0.5:
            return PricingResult(
                price=0.0,
                forward_fx=fwd_fx,
                payoff_type=payoff_type,
            )
        if is_cash:
            value = notional * cash_amount * df_d
        else:
            value = notional * df_d * fwd_fx
        return PricingResult(
            price=value,
            forward_fx=fwd_fx,
            payoff_type=payoff_type,
        )

    d1 = (np.log(fwd_fx / strike) + 0.5 * vol * vol * maturity_yrs) / total_std
    d2 = d1 - total_std
    if is_cash:
        prob = float(norm.cdf(d2) if is_call else norm.cdf(-d2))
        value = notional * cash_amount * df_d * prob
    else:
        prob = float(norm.cdf(d1) if is_call else norm.cdf(-d1))
        value = notional * df_d * fwd_fx * prob

    return PricingResult(
        price=value,
        forward_fx=fwd_fx,
        d1=float(d1),
        d2=float(d2),
        payoff_type=payoff_type,
    )


def price_digital_option(
    model: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
    strike: float = 1.0,
    maturity_yrs: float = 1.0,
    notional: float = 1.0,
    option_type: OptionType | str = OptionType.CALL,
    payoff_type: str = "cash",
    cash_amount: float = 1.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: int | None = 42,
    random_type: RandomSequenceType | str = RandomSequenceType.PSEUDO,
    scramble: bool = True,
    *,
    params: (
        FXModel
        | GarmanKohlhagenFXParams
        | HestonFXParams
        | None
    ) = None,
) -> PricingResult:
    r"""Price a binary (digital) FX option via Monte Carlo under any FX model.

    Payoffs (paid at :math:`T`):

    - **Cash-or-nothing** (call): :math:`N \times \texttt{cash\_amount} \times
      \mathbf{1}\{S(T) > K\}`.
    - **Asset-or-nothing** (call): :math:`N \times S(T) \times
      \mathbf{1}\{S(T) > K\}`.
    - Puts use the complementary exercise events :math:`\{S(T) < K\}`.

    Args:
        model: Foreign exchange model, either an instantiated
            :class:`~xvasim.models.base.FXModel` or a supported FX parameter
            dataclass.
        strike: Option strike (domestic per foreign).
        maturity_yrs: Expiry in years.
        notional: Notional (units of ``cash_amount`` for cash binaries,
            foreign-currency notional for asset binaries).
        option_type: :class:`OptionType` member or string (``'call'`` /
            ``'put'``).
        payoff_type: Either ``'cash'`` (cash-or-nothing) or ``'asset'``
            (asset-or-nothing).
        cash_amount: Fixed cash payout per notional unit paid at expiry.
        n_paths: Number of Monte Carlo paths.
        n_steps: Number of simulation time steps.
        seed: Random seed.
        random_type: Random sequence type (:class:`RandomSequenceType` or str).
        scramble: If True, applies scrambling to QMC sequences.
        params: Alternative to *model*: a supported parameter dataclass.

    Returns:
        :class:`PricingResult` with ``price``, ``std_error``,
        ``fx_terminal`` and (where available) ``analytical_benchmark_price``.

    Raises:
        ValueError: If *payoff_type* or *option_type* is invalid.
    """
    is_call = _resolve_option_type(option_type)
    is_cash = _resolve_payoff_type(payoff_type)
    fx_model = _resolve_fx_model(model=model, params=params)

    if isinstance(fx_model, TwoCurrencyFXModel):
        times, x_dom, _x_for, fx_paths = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        s_t = fx_paths[:, -1]
        dom_df = fx_model.domestic_ir_model.discount_path(times, x_dom)
        df_t = dom_df[:, -1]
    else:
        sim_res = fx_model.simulate_paths(
            maturity_yrs,
            n_paths,
            n_steps,
            random_type=random_type,
            seed=seed,
            scramble=scramble,
        )
        fx_paths = sim_res[-1] if isinstance(sim_res, tuple) else sim_res
        s_t = fx_paths[:, -1]
        if hasattr(fx_model, "domestic_discount_factor"):
            df_val = float(fx_model.domestic_discount_factor(maturity_yrs))
            df_t = np.full(n_paths, df_val, dtype=np.float64)
        else:
            df_t = np.ones(n_paths, dtype=np.float64)

    if is_call:
        exercised = s_t > strike
    else:
        exercised = s_t < strike
    exercised_arr = np.asarray(exercised, dtype=np.float64)

    if is_cash:
        payoff = notional * cash_amount * exercised_arr * df_t
    else:
        payoff = notional * s_t * exercised_arr * df_t

    price = float(np.mean(payoff))
    std_error = float(np.std(payoff) / np.sqrt(n_paths))

    try:
        ana_res = benchmark_price_digital_option(
            model=fx_model,
            strike=strike,
            maturity_yrs=maturity_yrs,
            notional=notional,
            option_type="call" if is_call else "put",
            payoff_type=payoff_type,
            cash_amount=cash_amount,
        )
        ana_price: float | None = ana_res["price"]
    except (TypeError, NotImplementedError):
        ana_price = None

    res_dict: dict[str, float | np.ndarray] = {
        "price": price,
        "std_error": std_error,
        "fx_terminal": s_t,
    }
    if ana_price is not None:
        res_dict["analytical_benchmark_price"] = ana_price

    return PricingResult(res_dict)
