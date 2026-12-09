# Phase 3 — HIT macropixel CDF carries a record-varying corrected azimuth

> **Depends on:** Phase 2 (the processor must produce the `(epoch, 15)` corrected `azimuth`)
> **Blocks:** none
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): assert the full `to_data_product_variables()` list; YAML must match the data product; justify tolerances
> - [`.claude/rules/no-comments.md`](../../rules/no-comments.md): the correction is explained in `VAR_NOTES` and `MODS`, not in code comments
> - [`phase-2-hit-macropixel-pitch-angles-use-corrected-azimuths.md`](phase-2-hit-macropixel-pitch-angles-use-corrected-azimuths.md): produces the 2D `azimuth` this phase writes
> - [`../249-codice-lo-l3b-spin-pulse-correction/phase-3-l3b-cdf-record-varying-spin-angle.md`](../249-codice-lo-l3b-spin-pulse-correction/phase-3-l3b-cdf-record-varying-spin-angle.md): the same change for CoDICE Lo `spin_angle`
> - [`../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md`](../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md): CDF context managers (§2), labels as Python strings (§3), quoted YAML (§4), `VAR_NOTES` wording (§5)
> - [`../250-codice-hi-l3b-spin-pulse-correction/DRIFT.md`](../250-codice-hi-l3b-spin-pulse-correction/DRIFT.md): `MODS` text is not asserted (§3)

## Goal

The L3 `macropixel` CDF stores `azimuth` as a record-varying `(epoch, 15)` variable holding the corrected sector centers.

- `azimuth` has `DEPEND_0: epoch`, `LABL_PTR_1: azimuth_label` and `UNITS: degrees`, and a `VAR_NOTES` saying it is corrected for the early spin pulse.
- `azimuth_label` stays non-record-varying and labels the 15 sectors `"0"` … `"14"`. Today the labels are the uncorrected azimuth values, which would no longer be correct.
- `measurement_pitch_angle` and `measurement_gyrophase` keep `DEPEND_1: azimuth` / `LABL_PTR_1: azimuth_label`, and gain a `VAR_NOTES` saying they come from corrected look directions.
- The global attributes gain the product's first `MODS` entry, for major version 2.

## Gherkin Feature & Scenarios

```gherkin
Feature: HIT macropixel CDF carries a record-varying corrected azimuth

  Scenario: The data product labels azimuths by sector index
    Given a HitPitchAngleDataProduct whose azimuth is [[10, 180, 350]]
    When to_data_product_variables is called
    Then the azimuth variable is that (1, 3) array
    And the azimuth_label variable is ["0", "1", "2"]
    And every other variable in the list is unchanged, in the same order

  Scenario: A processed macropixel CDF stores the corrected, record-varying azimuth
    Given the HIT L2 macropixel-intensity file for 2026-02-28, whose 144 epochs are all before 2026-07-08 15:50:17.173509 UTC
    And the MAG L1d and L2 norm-dsrf files for 2026-02-28
    When the HIT L3 macropixel job runs
    Then the output CDF's azimuth is record-varying with shape (144, 15)
    And every row equals (the L2 azimuth - 1.0336) wrapped into [0, 360)
    And azimuth has DEPEND_0 "epoch" and LABL_PTR_1 "azimuth_label"
    And azimuth_label is not record-varying and holds "0" through "14"
```

## Affected files

### Production

- `imap_l3_processing/hit/l3/sectored_products/models.py`: in `HitPitchAngleDataProduct.to_data_product_variables`, build `azimuth_label` from sector indices.
- `imap_l3_processing/cdf/config/imap_hit_l3_macropixel_variable_attrs.yaml`: `azimuth`, `azimuth_label`, `measurement_pitch_angle`, `measurement_gyrophase`.
- `imap_l3_processing/cdf/config/imap_hit_l3_macropixel_global_cdf_attrs.yaml`: `MODS`.

### Tests

- `tests/hit/l3/sectored_products/test_models.py`: `test_to_data_product_variables`.
- `tests/integration/test_hit_processor_integration.py`: `_run_hit_l3_product` and `test_hit_macropixel_product`.

## TDD steps

### 3.1 Red — Scenario: The data product labels azimuths by sector index

- In `test_to_data_product_variables`, change the product's `azimuth` to `np.array([[10, 180, 350]])`, one row for the test's one epoch.
- Change the expected `azimuth` entry to `NumpyArrayMatcher(np.array([[10, 180, 350]]))` and the `azimuth_label` entry to `["0", "1", "2"]`.
- Keep the rest of `expected_data_product_variables` and the single `assertEqual` on the whole list.
- Fails: `str(float(azimuth))` raises `TypeError` on a row of the 2D array.

### 3.2 Green

- Build the label as `[str(sector) for sector in range(self.azimuth.shape[-1])]`. A list of Python strings matches the existing label style and compares equal in `assertEqual` (see #249 DRIFT §3 for why not `np.arange(...).astype(str)`).

### 3.3 Red — Scenario: A processed macropixel CDF stores the corrected, record-varying azimuth

In `tests/integration/test_hit_processor_integration.py`:

- Add `import numpy as np` and `from spacepy.pycdf import CDF` at the top; neither is imported yet.
- Make `_run_hit_l3_product` return the `expected_output_path` it already builds, with return type `Path`. `mock_imap_data_access.__exit__` only stops patches and leaves the output on disk, so the test can open it after the helper returns. `test_hit_direct_events_product` ignores the return value.
- In `test_hit_macropixel_product`:
  - Read the L2 azimuth: `with CDF(str(l2_path)) as l2_cdf: l2_azimuth = l2_cdf["azimuth"][...]`, where `l2_path` is the macropixel-intensity entry of `input_files`.
  - `expected_azimuth = np.tile((l2_azimuth - 1.0336) % 360, (144, 1))`.
  - Open the output with `with CDF(str(output_path)) as cdf:` (#249 DRIFT §2) and assert:
    - `self.assertTrue(cdf["azimuth"].rv())`
    - `self.assertEqual((144, 15), cdf["azimuth"].shape)`
    - `np.testing.assert_allclose(cdf["azimuth"][...], expected_azimuth, rtol=1e-6)`. This `rtol` is looser than the default because `azimuth` is `CDF_REAL4` (float32), which keeps about 7 significant digits.
    - `self.assertEqual("epoch", cdf["azimuth"].attrs["DEPEND_0"])`
    - `self.assertEqual("azimuth_label", cdf["azimuth"].attrs["LABL_PTR_1"])`
    - `self.assertFalse(cdf["azimuth_label"].rv())`
    - `np.testing.assert_array_equal(cdf["azimuth_label"][...], [str(sector) for sector in range(15)])`
- Fails: the YAML still marks `azimuth` NRV, so `rv()` is False and `DEPEND_0` / `LABL_PTR_1` are missing.

### 3.4 Green

In `imap_hit_l3_macropixel_variable_attrs.yaml`:

- Under `azimuth`:
  - `RECORD_VARYING: RV`
  - add `DEPEND_0: epoch` and `LABL_PTR_1: azimuth_label`
  - `UNITS: degrees` (was `' '`)
  - `VAR_NOTES: Center of each spin sector, measured from the zero of spin phase in the HIT despun frame. Corrected for the early spacecraft spin pulse.` Quote it if the final text contains a colon (#249 DRIFT §4).
- Under `azimuth_label`: `CATDESC: Label for azimuth sector index`, `FIELDNAM: Azimuth sector label`.
- Under `measurement_pitch_angle` and `measurement_gyrophase`: `VAR_NOTES: Calculated from sector look directions corrected for the early spacecraft spin pulse.`

### 3.5 Major version 2 `MODS` (no Red)

- In `imap_hit_l3_macropixel_global_cdf_attrs.yaml`, under `imap_hit_l3_macropixel`, add the product's first entry, in the folded style of the CoDICE L3b file:

  ```yaml
  MODS:
    - >-
      Major version 2, Dec. <day>, 2026 - Correct azimuths for the early spacecraft spin pulse
      before calculating pitch angle and gyrophase.
      Azimuth is now record-varying and azimuth label holds sector indices.
  ```

  `<day>` is the day the YAML is written.
- Not asserted by a test (#250 DRIFT §3). Confirm by running the integration test and reading `cdf.attrs["MODS"]` once by hand, or with the `read-cdf` skill.

### 3.6 Refactor

- Run `uv run python -m unittest tests.integration.test_hit_processor_integration`. Both HIT integration tests pass.
- Optional, the user's call because it uploads the file to the external SKTEditor service: run `run_istp_compliance_check` on the macropixel output to confirm an RV `DEPEND_1` with an NRV `LABL_PTR_1` passes ISTP.

## Done criteria

- [ ] `test_to_data_product_variables` passes, with sector-index labels and the full variable list asserted.
- [ ] `test_hit_macropixel_product` passes, with the RV shape, corrected values, `DEPEND_0`, `LABL_PTR_1` and labels asserted.
- [ ] `azimuth` has `UNITS: degrees` and a spin-pulse `VAR_NOTES`; `measurement_pitch_angle` and `measurement_gyrophase` have a `VAR_NOTES`.
- [ ] The macropixel global attributes have the major version 2 `MODS` entry.
- [ ] `uv run python -m unittest discover -s tests/hit -t .`, `uv run python -m unittest tests.integration.test_hit_processor_integration` and `uv run python -m unittest discover tests` pass (skipping the Docker-only GLOWS tests if Docker isn't running).
- [ ] `uv run ruff check .` and `uv run ruff format --check .` are clean.
