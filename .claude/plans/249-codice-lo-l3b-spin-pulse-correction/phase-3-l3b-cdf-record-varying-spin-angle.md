# Phase 3 — L3b CDFs carry a record-varying spin angle

> **Depends on:** Phase 2 (the processor must produce the `(epoch, 24)` corrected `spin_angle`)
> **Blocks:** none
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): assert the full `to_data_product_variables()` list; YAML must match the data product; justify tolerances
> - [`.claude/rules/no-comments.md`](../../rules/no-comments.md): the correction is explained in `VAR_NOTES`, not in code comments
> - [`phase-2-l3b-spin-angle-corrected-per-epoch.md`](phase-2-l3b-spin-angle-corrected-per-epoch.md): produces the 2D `spin_angle` this phase writes

## Goal

Every L3b `lo-SPECIES-3d-distribution` CDF (hplus, heplus, heplusplus, oplus6) stores `spin_angle` as a record-varying `(epoch, 24)` variable holding the corrected bin centers.

- `spin_angle` has `DEPEND_0: epoch` and `LABL_PTR_1: spin_angle_label`.
- Its `VAR_NOTES` explain the spin-pulse correction.
- `spin_angle_label` stays non-record-varying and labels the 24 spin sectors `"0"` … `"23"`. Today the labels are the uncorrected angle values, which would no longer be correct.
- The species data and uncertainty variables keep `DEPEND_2: spin_angle` and `LABL_PTR_2: spin_angle_label`.

## Gherkin Feature & Scenarios

```gherkin
Feature: L3b CDFs carry a record-varying spin angle

  Scenario: The data product labels spin angles by spin-sector index
    Given a CodiceLoL3b3dDistributionDataProduct whose spin_angle is [[40, 50, 60], [41, 51, 61]]
    When to_data_product_variables is called
    Then the spin_angle variable is that (2, 3) array
    And the spin_angle_label variable is ["0", "1", "2"]
    And every other variable in the list is unchanged, in the same order

  Scenario: A processed L3b CDF stores the corrected, record-varying spin angle
    Given the L3a lo-direct-events file for 2026-05-04, whose 10 epochs are all before 2026-07-08 15:50:17.173509 UTC
    When the CoDICE L3b lo-SPECIES-3d-distribution job runs for each of hplus, heplus, heplusplus and oplus6
    Then each output CDF's spin_angle is record-varying with shape (10, 24)
    And every row equals (the L3a spin_angle_bin + 45.9086 - 1.0336) wrapped into [0, 360)
    And spin_angle has DEPEND_0 "epoch" and LABL_PTR_1 "spin_angle_label"
    And spin_angle_label is not record-varying and holds "0" through "23"
```

## Affected files

### Production

- `imap_l3_processing/codice/l3/lo/models.py`: in `CodiceLoL3b3dDistributionDataProduct.to_data_product_variables`, set `spin_angle_label` from sector indices.
- `imap_l3_processing/cdf/config/imap_codice_l3b_lo-hplus-3d-distribution_variable_attrs.yaml`
- `imap_l3_processing/cdf/config/imap_codice_l3b_lo-heplus-3d-distribution_variable_attrs.yaml`
- `imap_l3_processing/cdf/config/imap_codice_l3b_lo-heplusplus-3d-distribution_variable_attrs.yaml`
- `imap_l3_processing/cdf/config/imap_codice_l3b_lo-oplus6-3d-distribution_variable_attrs.yaml`

### Tests

- `tests/codice/l3/lo/test_models.py`: `test_codice_lo_3d_distributions_data_product`.
- `tests/integration/test_codice_processor_integration.py`: `test_codice_lo_3d_distributions`.

## TDD steps

### 3.1 Red — Scenario: The data product labels spin angles by spin-sector index

- In `test_codice_lo_3d_distributions_data_product`, change `spin_angle` to `np.array([[40, 50, 60], [41, 51, 61]])`.
- Change the `SPIN_ANGLE_LABEL_VAR_NAME` assertion to expect `np.array(["0", "1", "2"])`.
- Keep the variable count (19) and every other `assert_variable_attributes` call so the full list is still checked.
- Fails: the label is currently `spin_angle.astype(str)`, a `(2, 3)` array of angle strings.

### 3.2 Green

- In `to_data_product_variables`, build the label as `np.arange(self.spin_angle.shape[-1]).astype(str)`.

### 3.3 Red — Scenario: A processed L3b CDF stores the corrected, record-varying spin angle

- Add `import numpy as np` at the top of `tests/integration/test_codice_processor_integration.py`; it isn't imported there yet.
- In `test_codice_lo_3d_distributions`, inside the per-species `subTest` and after the existence check, open the output read-only with `CDF(str(expected_output_path), readonly=True)`. `CDF` is already imported.
- Read `spin_angle_bin` from the input fixture `imap_codice_l3a_lo-direct-events_20260504_v003.cdf` (read-only) to build `expected = np.tile((spin_angle_bin + 45.9086 - 1.0336) % 360, (10, 1))`.
- Assert:
  - `self.assertTrue(cdf["spin_angle"].rv())`
  - `self.assertEqual((10, 24), cdf["spin_angle"].shape)`
  - `np.testing.assert_allclose(cdf["spin_angle"][...], expected, rtol=1e-6)`. This `rtol` is looser than the default because `spin_angle` is written as `CDF_FLOAT` (float32), which keeps about 7 significant digits.
  - `self.assertEqual("epoch", cdf["spin_angle"].attrs["DEPEND_0"])`
  - `self.assertEqual("spin_angle_label", cdf["spin_angle"].attrs["LABL_PTR_1"])`
  - `self.assertFalse(cdf["spin_angle_label"].rv())`
  - `np.testing.assert_array_equal(cdf["spin_angle_label"][...], [str(i) for i in range(24)])`
- Fails: the YAML still marks `spin_angle` NRV, so `rv()` is False and `DEPEND_0` / `LABL_PTR_1` are missing.

### 3.4 Green

- In each of the four L3b Lo species YAMLs, under `spin_angle`:
  - add `RECORD_VARYING: RV`, placed after the `support_data` merge so it overrides the anchor's NRV;
  - add `DEPEND_0: epoch` and `LABL_PTR_1: spin_angle_label`;
  - replace `VAR_NOTES` with: `Center of each spin sector, measured from +X axis in DPS frame, increasing in direction of spacecraft rotation. Corrected for the early spacecraft spin pulse: 1.0336 degrees subtracted before 2026-07-08T15:50:17.173509 UTC, 2.3556 degrees subtracted until 2026-09-30T19:33:05.252389 UTC, no correction after.`
- Under `spin_angle_label`, set `CATDESC: Label for spin sector index` and `FIELDNAM: Spin sector label`.
- Leave `spin_angle_delta` and the species variables' `DEPEND_2` / `LABL_PTR_2` unchanged.

### 3.5 Refactor

- Diff the four YAMLs against each other to confirm the `spin_angle` / `spin_angle_label` blocks are identical (`imap_codice_l3b_lo-heplusplus-3d-distribution_variable_attrs.yaml` has a stray trailing blank line, which can stay).

## Done criteria

- [ ] `test_codice_lo_3d_distributions_data_product` passes, with sector-index labels and the full variable list asserted.
- [ ] `test_codice_lo_3d_distributions` passes for all four species, with the RV shape, corrected values, `DEPEND_0`, `LABL_PTR_1` and labels asserted.
- [ ] All four species YAMLs carry identical `spin_angle` / `spin_angle_label` blocks.
- [ ] `uv run python -m unittest discover -s tests/codice -t .` and `uv run python -m unittest tests.integration.test_codice_processor_integration` pass.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` are clean.
- [ ] Optional, the user's call because it uploads the file to the external SKTEditor service: run `run_istp_compliance_check` on one L3b output to confirm an RV `DEPEND_2` with an NRV `LABL_PTR` passes ISTP.
