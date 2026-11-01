"""Two-factor Linear Gauss-Markov (LGM) interest rate model implementation.

This module implements the two-factor Linear Gauss-Markov model as an
:class:`~xvasim.models.base.InterestRateModel`. The model combines two
independent Gaussian factors that share a common mean-reversion speed, and
exposes the combined state ``x = x1 + x2`` whose distribution is Gaussian with
accumulated variance equal to the sum of the factor variances.

Public API
----------
- :class:`TwoFactorLGM` — two-factor Linear Gauss-Markov interest rate model.
- :class:`TwoFactorLGMParams` — two-factor LGM parameters dataclass.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..registry import ModelRegistry
from .lgm import LGMModel, LGMParams


@dataclasses.dataclass(frozen=True)
class TwoFactorLGMParams:
    """Calibrated parameters for a two-factor Linear Gauss-Markov model.

    Two independent Gaussian factors share the mean-reversion speed
    ``kappa_ann`` and evolve on a common piecewise-constant volatility grid
    ``sigma_grid_yrs``. Factor ``j`` carries volatility ``sigma_values_ann[j, i]``
    on grid segment ``i`` (segment boundaries are given by
    ``sigma_grid_yrs``).

    Attributes:
        kappa_ann: Shared mean-reversion speed (annualised, e.g. 0.03).
        sigma_grid_yrs: 1-D array of volatility breakpoint times (years) for the
            shared grid. Must be sorted in ascending order with strictly
            positive entries.
        sigma_values_ann: 2-D array of shape ``(n_factors=2, n_segments)`` giving
            the per-factor volatilities per grid segment (factor-major rows).
            Must have exactly two rows aligned with *sigma_grid_yrs*.
        discount_curve_yrs: 1-D array of tenors (years) defining the risk-free
            discount curve. Must be sorted ascending and start at or above 0.
        discount_factors: 1-D array of discount factors corresponding to
            *discount_curve_yrs*. Same length as *discount_curve_yrs*.
    """

    kappa_ann: float
    sigma_grid_yrs: np.ndarray
    sigma_values_ann: np.ndarray
    discount_curve_yrs: np.ndarray
    discount_factors: np.ndarray


@ModelRegistry.register("interest_rate", "two_factor_lgm")
@ModelRegistry.register("interest_rate", "two_factor_gaussian")
class TwoFactorLGM(LGMModel):
    """Two-factor Linear Gauss-Markov (LGM) interest rate model.

    The model couples two independent Gaussian factors that share the
    mean-reversion speed ``kappa_ann``:

    .. math::
        dx_i(t) = -\\kappa x_i(t)\\,dt + \\sigma_i(t)\\,dW_i(t),
        \\qquad x(t) = x_1(t) + x_2(t).

    The observable state ``x`` is Gaussian with accumulated variance
    ``\\zeta(t) = \\zeta_1(t) + \\zeta_2(t)``, so the single-factor LGM analytic
    expressions (discount bonds, accumulated variance, swaption normal
    volatilities) apply to the combined factor sum with the summed quantities.
    """

    def __init__(
        self,
        params: TwoFactorLGMParams | None = None,
        *,
        kappa_ann: float = 0.03,
        sigma_grid_yrs: np.ndarray | None = None,
        sigma_values_ann: np.ndarray | None = None,
        discount_curve_yrs: np.ndarray | None = None,
        discount_factors: np.ndarray | None = None,
    ) -> None:
        """Initialize a two-factor Linear Gauss-Markov interest rate model.

        Can be initialized either from a pre-built :class:`TwoFactorLGMParams`
        instance or with individual keyword arguments.
        """
        if params is None:
            if (
                sigma_grid_yrs is None
                or sigma_values_ann is None
                or discount_curve_yrs is None
                or discount_factors is None
            ):
                msg = (
                    "Must supply either a TwoFactorLGMParams instance or all of "
                    "sigma_grid_yrs, sigma_values_ann, discount_curve_yrs, "
                    "discount_factors"
                )
                raise ValueError(msg)
            params = TwoFactorLGMParams(
                kappa_ann=kappa_ann,
                sigma_grid_yrs=np.asarray(sigma_grid_yrs, dtype=np.float64),
                sigma_values_ann=np.asarray(sigma_values_ann, dtype=np.float64),
                discount_curve_yrs=np.asarray(discount_curve_yrs, dtype=np.float64),
                discount_factors=np.asarray(discount_factors, dtype=np.float64),
            )
        self._two_factor_params = params
        sigma_mat = np.asarray(params.sigma_values_ann, dtype=np.float64)
        n_segments = len(params.sigma_grid_yrs)
        sigma_eff = np.sqrt(
            sigma_mat[0, :n_segments] ** 2 + sigma_mat[1, :n_segments] ** 2
        )
        super().__init__(
            params=LGMParams(
                kappa_ann=params.kappa_ann,
                sigma_grid_yrs=params.sigma_grid_yrs,
                sigma_values_ann=sigma_eff,
                discount_curve_yrs=params.discount_curve_yrs,
                discount_factors=params.discount_factors,
            ),
        )

    @property
    def model_name(self) -> str:
        """Returns 'two_factor_lgm'."""
        return "two_factor_lgm"

    @property
    def num_factors(self) -> int:
        """Returns 2 (two independent Gaussian factors)."""
        return 2

    @property
    def two_factor_params(self) -> TwoFactorLGMParams:
        """The underlying two-factor :class:`TwoFactorLGMParams`."""
        return self._two_factor_params
