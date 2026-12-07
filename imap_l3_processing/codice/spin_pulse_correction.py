from datetime import datetime

import numpy as np

CODICE_SPIN_PULSE_FIRST_CORRECTION_DEGREES = 1.0336
CODICE_SPIN_PULSE_SECOND_CORRECTION_START = datetime(2026, 7, 8, 15, 50, 17, 173509)
CODICE_SPIN_PULSE_SECOND_CORRECTION_DEGREES = 2.3556
CODICE_SPIN_PULSE_CORRECTION_END = datetime(2026, 9, 30, 19, 33, 5, 252389)


def calculate_spin_pulse_phase_correction(epochs: np.ndarray) -> np.ndarray:
    return np.select(
        [
            epochs < CODICE_SPIN_PULSE_SECOND_CORRECTION_START,
            epochs < CODICE_SPIN_PULSE_CORRECTION_END,
        ],
        [
            CODICE_SPIN_PULSE_FIRST_CORRECTION_DEGREES,
            CODICE_SPIN_PULSE_SECOND_CORRECTION_DEGREES,
        ],
        default=0.0,
    )
