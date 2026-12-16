import unittest
from pathlib import Path

import numpy as np

from imap_l3_processing.hit.l3.electron.science.electron_intensity_factors import (
    ElectronIntensityFactors,
)
from tests.test_helpers import get_test_data_path, with_tempdir

FIXTURE_PATH = get_test_data_path(
    "hit/electron/imap_hit_electron-intensity-factors_20260513_v002.csv"
)


class TestElectronIntensityFactors(unittest.TestCase):
    def test_from_file_parses_attached_ancillary_into_per_side_factors_and_energy_bins(
        self,
    ) -> None:
        factors = ElectronIntensityFactors.from_file(FIXTURE_PATH)

        np.testing.assert_array_equal(factors.a_side_rate_indices, [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(factors.b_side_rate_indices, [10, 11, 12, 13, 14, 15])
        np.testing.assert_allclose(factors.delta_e_mev, [0.3, 0.1, 0.4, 0.4, 0.8, 88])
        np.testing.assert_allclose(
            factors.geometry_factor_cm2_sr,
            [2.865788, 3.107477, 3.368971, 3.251422, 1.807450, 0.3447303],
        )
        np.testing.assert_allclose(
            factors.a_side_background, [0.0007934, 20.75, 27.64, 26.34, 13.4, 6.674]
        )
        np.testing.assert_allclose(
            factors.b_side_background, [0.0002645, 28.5, 24.55, 28.0, 13.85, 5.895]
        )
        np.testing.assert_allclose(factors.energy_lower_mev, [0, 0.3, 0.4, 0.8, 1.2, 2.0])
        np.testing.assert_allclose(factors.energy_upper_mev, [0.3, 0.4, 0.8, 1.2, 2.0, 90.0])
        np.testing.assert_allclose(
            factors.energy_center_mev,
            [
                0.15,
                np.sqrt(0.3 * 0.4),
                np.sqrt(0.4 * 0.8),
                np.sqrt(0.8 * 1.2),
                np.sqrt(1.2 * 2.0),
                np.sqrt(2.0 * 90.0),
            ],
        )
        self.assertEqual(
            factors.energy_labels,
            [
                "<300 keV",
                "300-400 keV",
                "400-800 keV",
                "800-1200 keV",
                "1200-2000 keV",
                ">2000 keV",
            ],
        )

    @with_tempdir
    def test_from_file_rejects_malformed_ancillary(self, temp_dir: Path) -> None:
        header, *rows = FIXTURE_PATH.read_text(encoding="utf-8-sig").splitlines()
        v001_layout = [",".join(row.split(",")[:5]) for row in rows]
        v001_header = "IALIRT_Rate_A_side,IALIRT_Rate_B_side,delta_E_MeV,Gfavg_cm2_sr,b"
        defects = {
            "five data rows": ([header, *rows[:5]], "Expected 6 energy bins"),
            "v001 header": ([v001_header, *v001_layout], "Unexpected header"),
        }
        for defect, (lines, message_fragment) in defects.items():
            path = temp_dir / f"{defect}.csv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.subTest(defect=defect):
                with self.assertRaises(ValueError) as context:
                    ElectronIntensityFactors.from_file(path)
                self.assertIn(str(path), str(context.exception))
                self.assertIn(message_fragment, str(context.exception))
