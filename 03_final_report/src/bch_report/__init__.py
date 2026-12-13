"""CSCI5540 Final Report: BCH-Alt Recurrent-State Quantization Suite."""

from .hadamard import fwht, make_random_signs, BilateralHadamardTransform
from .quantizers import (
    NF4_LEVELS,
    NVFP4_LEVELS,
    QuantizedState,
    BaseStateQuantizer,
    FullPrecisionQuantizer,
    NaiveAbsMaxQuantizer,
    DAMPQuantizer,
    LeapQuantQuantizer,
    BCHAltQuantizer,
    BCHv2Quantizer,
    BCHv3Quantizer,
    BCHHybridQuantizer,
    build_quantizer,
)
from .calibration import (
    solve_bch_alt_bcd,
    solve_bch_v2_closed_form,
    gp_log_objective,
    compute_temporal_gamma,
    CalibrationStatsCollector,
)

__all__ = [
    "fwht",
    "make_random_signs",
    "BilateralHadamardTransform",
    "NF4_LEVELS",
    "QuantizedState",
    "BaseStateQuantizer",
    "FullPrecisionQuantizer",
    "NaiveAbsMaxQuantizer",
    "DAMPQuantizer",
    "LeapQuantQuantizer",
    "BCHAltQuantizer",
    "BCHv2Quantizer",
    "build_quantizer",
    "solve_bch_alt_bcd",
    "solve_bch_v2_closed_form",
    "gp_log_objective",
    "compute_temporal_gamma",
    "CalibrationStatsCollector",
]
