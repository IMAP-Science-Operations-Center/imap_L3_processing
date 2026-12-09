from datetime import datetime

import numpy as np

SPIN_PULSE_FIRST_CORRECTION_DEGREES = 1.0336
SPIN_PULSE_SECOND_CORRECTION_START = datetime(2026, 7, 8, 15, 50, 17, 173509)
SPIN_PULSE_SECOND_CORRECTION_DEGREES = 2.3556
SPIN_PULSE_CORRECTION_END = datetime(2026, 9, 30, 19, 33, 5, 252389)


def calculate_spin_pulse_phase_correction(epochs: np.ndarray) -> np.ndarray:
    return np.select(
        [
            epochs < SPIN_PULSE_SECOND_CORRECTION_START,
            epochs < SPIN_PULSE_CORRECTION_END,
        ],
        [
            SPIN_PULSE_FIRST_CORRECTION_DEGREES,
            SPIN_PULSE_SECOND_CORRECTION_DEGREES,
        ],
        default=0.0,
    )
