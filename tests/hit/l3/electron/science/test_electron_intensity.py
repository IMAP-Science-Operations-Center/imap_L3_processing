import unittest

import numpy as np

from imap_l3_processing.hit.l3.electron.science.electron_intensity import (
    calculate_electron_intensities,
)
from imap_l3_processing.hit.l3.electron.science.electron_intensity_factors import (
    ElectronIntensityFactors,
)


class TestElectronIntensity(unittest.TestCase):
    def test_converts_a_and_b_side_rates_to_intensities_with_frame_divisor(self) -> None:
        factors = ElectronIntensityFactors(
            a_side_rate_indices=np.arange(6),
            b_side_rate_indices=np.arange(10, 16),
            delta_e_mev=np.full(6, 0.5),
            geometry_factor_cm2_sr=np.full(6, 2.0),
            a_side_background=np.zeros(6),
            b_side_background=np.zeros(6),
        )
        rate_index = np.arange(20)
        rates = np.tile(60 * (rate_index + 1), (2, 1)).astype(float)
        rates_delta_plus = np.tile(6 * (rate_index + 1), (2, 1)).astype(float)
        rates_delta_minus = np.tile(3 * (rate_index + 1), (2, 1)).astype(float)
        rates[1, 12] = np.nan
        rates_delta_plus[1, 12] = np.nan
        rates_delta_minus[1, 12] = np.nan

        result = calculate_electron_intensities(
            rates, rates_delta_plus, rates_delta_minus, factors
        )

        expected_a_side = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 1))
        expected_a_side_delta_plus = np.tile([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (2, 1))
        expected_a_side_delta_minus = np.tile([0.05, 0.10, 0.15, 0.20, 0.25, 0.30], (2, 1))
        expected_b_side = np.tile([11.0, 12.0, 13.0, 14.0, 15.0, 16.0], (2, 1))
        expected_b_side[1, 2] = np.nan
        expected_b_side_delta_plus = np.tile([1.1, 1.2, 1.3, 1.4, 1.5, 1.6], (2, 1))
        expected_b_side_delta_plus[1, 2] = np.nan
        expected_b_side_delta_minus = np.tile([0.55, 0.60, 0.65, 0.70, 0.75, 0.80], (2, 1))
        expected_b_side_delta_minus[1, 2] = np.nan

        np.testing.assert_allclose(result.a_side, expected_a_side)
        np.testing.assert_allclose(result.a_side_delta_plus, expected_a_side_delta_plus)
        np.testing.assert_allclose(result.a_side_delta_minus, expected_a_side_delta_minus)
        np.testing.assert_allclose(result.b_side, expected_b_side, equal_nan=True)
        np.testing.assert_allclose(
            result.b_side_delta_plus, expected_b_side_delta_plus, equal_nan=True
        )
        np.testing.assert_allclose(
            result.b_side_delta_minus, expected_b_side_delta_minus, equal_nan=True
        )
        np.testing.assert_array_equal(np.argwhere(np.isnan(result.b_side)), [[1, 2]])
        self.assertFalse(np.isnan(result.a_side).any())

    def test_subtracts_each_sides_own_background_and_applies_bin_width_and_geometry_factor(
        self,
    ) -> None:
        delta_e_mev = np.array([0.3, 0.1, 0.4, 0.4, 0.8, 88.0])
        geometry_factor_cm2_sr = np.array(
            [2.865788, 3.107477, 3.368971, 3.251422, 1.807450, 0.3447303]
        )
        a_side_background = np.array([6.0, 0.0, 12.0, 0.0, 0.0, 0.0])
        b_side_background = np.array([0.0, 3.0, 0.0, 9.0, 0.0, 1.5])
        factors = ElectronIntensityFactors(
            a_side_rate_indices=np.arange(6),
            b_side_rate_indices=np.arange(10, 16),
            delta_e_mev=delta_e_mev,
            geometry_factor_cm2_sr=geometry_factor_cm2_sr,
            a_side_background=a_side_background,
            b_side_background=b_side_background,
        )
        counts = np.full((1, 20), 600.0)

        result = calculate_electron_intensities(counts, counts, counts, factors)

        per_bin_divisor = 60 * delta_e_mev * geometry_factor_cm2_sr
        expected_uncertainty = (600.0 / per_bin_divisor).reshape(1, 6)
        np.testing.assert_allclose(
            result.a_side, ((600.0 - a_side_background) / per_bin_divisor).reshape(1, 6)
        )
        np.testing.assert_allclose(
            result.b_side, ((600.0 - b_side_background) / per_bin_divisor).reshape(1, 6)
        )
        np.testing.assert_allclose(result.a_side_raw, expected_uncertainty)
        np.testing.assert_allclose(result.b_side_raw, expected_uncertainty)
        np.testing.assert_allclose(result.a_side_delta_plus, expected_uncertainty)
        np.testing.assert_allclose(result.a_side_delta_minus, expected_uncertainty)
        np.testing.assert_allclose(result.b_side_delta_plus, expected_uncertainty)
        np.testing.assert_allclose(result.b_side_delta_minus, expected_uncertainty)

    def test_keeps_negative_intensity_below_background_and_reports_raw_intensity(
        self,
    ) -> None:
        factors = ElectronIntensityFactors(
            a_side_rate_indices=np.arange(6),
            b_side_rate_indices=np.arange(10, 16),
            delta_e_mev=np.full(6, 0.5),
            geometry_factor_cm2_sr=np.full(6, 2.0),
            a_side_background=np.array([60.0, 60.0, 60.0, 30.0, 30.0, 30.0]),
            b_side_background=np.array([0.0, 0.0, 120.0, 120.0, 120.0, 120.0]),
        )
        rates = np.zeros((2, 20))
        rates[0, 0:6] = [30.0, 60.0, 180.0, 30.0, 90.0, 0.0]
        rates[0, 10:16] = [30.0, 60.0, 180.0, 30.0, 90.0, 0.0]
        rates[1, 0:6] = [60.0, 120.0, 60.0, 90.0, 30.0, np.nan]
        rates[1, 10:16] = [0.0, 60.0, 240.0, 60.0, np.nan, 120.0]
        rates_delta_plus = np.arange(1.0, 41.0).reshape(2, 20) * 6.0
        rates_delta_minus = np.arange(1.0, 41.0).reshape(2, 20) * 3.0

        result = calculate_electron_intensities(
            rates, rates_delta_plus, rates_delta_minus, factors
        )

        expected_a_side = np.array(
            [
                [-0.5, 0.0, 2.0, 0.0, 1.0, -0.5],
                [0.0, 1.0, 0.0, 1.0, 0.0, np.nan],
            ]
        )
        expected_b_side = np.array(
            [
                [0.5, 1.0, 1.0, -1.5, -0.5, -2.0],
                [0.0, 1.0, 2.0, -1.0, np.nan, 0.0],
            ]
        )
        np.testing.assert_allclose(result.a_side, expected_a_side, equal_nan=True)
        np.testing.assert_allclose(result.b_side, expected_b_side, equal_nan=True)
        np.testing.assert_array_equal(np.argwhere(np.isnan(result.a_side)), [[1, 5]])
        np.testing.assert_array_equal(np.argwhere(np.isnan(result.b_side)), [[1, 4]])
        expected_a_side_raw = np.array(
            [
                [0.5, 1.0, 3.0, 0.5, 1.5, 0.0],
                [1.0, 2.0, 1.0, 1.5, 0.5, np.nan],
            ]
        )
        expected_b_side_raw = np.array(
            [
                [0.5, 1.0, 3.0, 0.5, 1.5, 0.0],
                [0.0, 1.0, 4.0, 1.0, np.nan, 2.0],
            ]
        )
        np.testing.assert_allclose(result.a_side_raw, expected_a_side_raw, equal_nan=True)
        np.testing.assert_allclose(result.b_side_raw, expected_b_side_raw, equal_nan=True)
        np.testing.assert_array_equal(np.argwhere(np.isnan(result.a_side_raw)), [[1, 5]])
        np.testing.assert_array_equal(np.argwhere(np.isnan(result.b_side_raw)), [[1, 4]])
        np.testing.assert_allclose(result.a_side_delta_plus, rates_delta_plus[:, 0:6] / 60)
        np.testing.assert_allclose(result.a_side_delta_minus, rates_delta_minus[:, 0:6] / 60)
        np.testing.assert_allclose(result.b_side_delta_plus, rates_delta_plus[:, 10:16] / 60)
        np.testing.assert_allclose(result.b_side_delta_minus, rates_delta_minus[:, 10:16] / 60)

    def test_rejects_rates_without_twenty_ialirt_entries(self) -> None:
        factors = ElectronIntensityFactors(
            a_side_rate_indices=np.arange(6),
            b_side_rate_indices=np.arange(10, 16),
            delta_e_mev=np.full(6, 0.5),
            geometry_factor_cm2_sr=np.full(6, 2.0),
            a_side_background=np.zeros(6),
            b_side_background=np.zeros(6),
        )
        rates = np.ones((2, 19))

        with self.assertRaises(ValueError) as context:
            calculate_electron_intensities(rates, rates, rates, factors)

        self.assertIn("20 I-ALiRT rates", str(context.exception))
