"""Model-agnostic analytical and Monte Carlo pricing engine for derivatives.

This package implements analytical and Monte Carlo derivative pricing across:
- Foreign exchange forwards, European currency options, and binary options
  (:mod:`xvasim.pricing.fx`).
- Zero-coupon and year-on-year inflation swaps, and European CPI options
  (:mod:`xvasim.pricing.inflation`).
- Single-currency IRS, FRA, European swaptions, caps/floors, and STIR futures
  (:mod:`xvasim.pricing.ir`).
- Co-terminal Bermudan swaptions (:mod:`xvasim.pricing.bermudan`).
- Single-name Credit Default Swaps (:mod:`xvasim.pricing.credit`).
- Cross-currency swaps (:mod:`xvasim.pricing.cross_currency`).
- IR swaption & FX smile calibration (:mod:`xvasim.pricing.calibration`).
"""

from ..models.fx.heston import convert_rr_bf_to_strikes_and_vols, malz_delta_smile
from ..models.ir.lgm import LGMParams
from .bermudan import (
    benchmark_price_bermudan_swaption,
    price_bermudan_swaption,
)
from .calibration import (
    calibrate_fx_model_to_rr_bf,
    calibrate_ir_model_to_swaptions,
)
from .common import OptionType, PricingResult, SwapLegType
from .credit import (
    benchmark_price_credit_default_swap,
    price_credit_default_swap,
)
from .cross_currency import (
    benchmark_price_cross_currency_swap,
    price_cross_currency_swap,
)
from .fx import (
    benchmark_price_digital_option,
    benchmark_price_foreign_exchange_forward,
    benchmark_price_foreign_exchange_option,
    price_digital_option,
    price_foreign_exchange_forward,
    price_foreign_exchange_option,
)
from .inflation import (
    benchmark_price_consumer_price_index_option,
    benchmark_price_year_on_year_inflation_swap,
    benchmark_price_zero_coupon_inflation_swap,
    price_consumer_price_index_option,
    price_year_on_year_inflation_swap,
    price_zero_coupon_inflation_swap,
)
from .ir import (
    benchmark_price_cap_floor,
    benchmark_price_forward_rate_agreement,
    benchmark_price_interest_rate_swap,
    benchmark_price_stir_future,
    benchmark_price_swaption,
    price_cap_floor,
    price_forward_rate_agreement,
    price_interest_rate_swap,
    price_stir_future,
    price_swaption,
)

__all__ = [
    "LGMParams",
    "OptionType",
    "PricingResult",
    "SwapLegType",
    "benchmark_price_bermudan_swaption",
    "benchmark_price_cap_floor",
    "benchmark_price_consumer_price_index_option",
    "benchmark_price_credit_default_swap",
    "benchmark_price_cross_currency_swap",
    "benchmark_price_digital_option",
    "benchmark_price_foreign_exchange_forward",
    "benchmark_price_foreign_exchange_option",
    "benchmark_price_forward_rate_agreement",
    "benchmark_price_interest_rate_swap",
    "benchmark_price_stir_future",
    "benchmark_price_swaption",
    "benchmark_price_year_on_year_inflation_swap",
    "benchmark_price_zero_coupon_inflation_swap",
    "calibrate_fx_model_to_rr_bf",
    "calibrate_ir_model_to_swaptions",
    "convert_rr_bf_to_strikes_and_vols",
    "malz_delta_smile",
    "price_bermudan_swaption",
    "price_cap_floor",
    "price_consumer_price_index_option",
    "price_credit_default_swap",
    "price_cross_currency_swap",
    "price_digital_option",
    "price_foreign_exchange_forward",
    "price_foreign_exchange_option",
    "price_forward_rate_agreement",
    "price_interest_rate_swap",
    "price_stir_future",
    "price_swaption",
    "price_year_on_year_inflation_swap",
    "price_zero_coupon_inflation_swap",
]
