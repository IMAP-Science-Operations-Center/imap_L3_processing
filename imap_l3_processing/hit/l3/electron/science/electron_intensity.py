from dataclasses import dataclass

import numpy as np

from imap_l3_processing.hit.l3.electron.science.electron_intensity_factors import (
    ElectronIntensityFactors,
)

SECONDS_PER_L1B_FRAME = 60
IALIRT_RATE_COUNT = 20


@dataclass
class ElectronIntensities:
    a_side: np.ndarray
    a_side_delta_plus: np.ndarray
    a_side_delta_minus: np.ndarray
    b_side: np.ndarray
    b_side_delta_plus: np.ndarray
    b_side_delta_minus: np.ndarray
    a_side_raw: np.ndarray
    b_side_raw: np.ndarray


def calculate_electron_intensities(
    rates: np.ndarray,
    rates_delta_plus: np.ndarray,
    rates_delta_minus: np.ndarray,
    factors: ElectronIntensityFactors,
) -> ElectronIntensities:
    if rates.shape[1] != IALIRT_RATE_COUNT:
        raise ValueError(
            f"Expected {IALIRT_RATE_COUNT} I-ALiRT rates per epoch, got {rates.shape[1]}"
        )
    per_bin_divisor = SECONDS_PER_L1B_FRAME * factors.delta_e_mev * factors.geometry_factor_cm2_sr
    a_idx = factors.a_side_rate_indices
    b_idx = factors.b_side_rate_indices
    return ElectronIntensities(
        a_side=(rates[:, a_idx] - factors.a_side_background) / per_bin_divisor,
        a_side_delta_plus=rates_delta_plus[:, a_idx] / per_bin_divisor,
        a_side_delta_minus=rates_delta_minus[:, a_idx] / per_bin_divisor,
        b_side=(rates[:, b_idx] - factors.b_side_background) / per_bin_divisor,
        b_side_delta_plus=rates_delta_plus[:, b_idx] / per_bin_divisor,
        b_side_delta_minus=rates_delta_minus[:, b_idx] / per_bin_divisor,
        a_side_raw=rates[:, a_idx] / per_bin_divisor,
        b_side_raw=rates[:, b_idx] / per_bin_divisor,
    )
