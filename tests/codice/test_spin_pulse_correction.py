import unittest
from datetime import datetime

import numpy as np

from imap_l3_processing.codice.spin_pulse_correction import (
    calculate_spin_pulse_phase_correction,
)


class TestSpinPulseCorrection(unittest.TestCase):
    def test_spin_pulse_phase_correction_depends_on_spin_pulse_period_of_each_epoch(self):
        epochs = np.array(
            [
                datetime(2025, 10, 1),
                datetime(2026, 7, 8, 15, 50, 17, 173508),
                datetime(2026, 7, 8, 15, 50, 17, 173509),
                datetime(2026, 9, 30, 19, 33, 5, 252388),
                datetime(2026, 9, 30, 19, 33, 5, 252389),
                datetime(2026, 12, 1),
            ],
            dtype=object,
        )

        result = calculate_spin_pulse_phase_correction(epochs)

        np.testing.assert_array_equal(result, np.array([1.0336, 1.0336, 2.3556, 2.3556, 0.0, 0.0]))
