# Phase 2 — L3b spin-angle bin centers are corrected per epoch

> **Depends on:** Phase 1 (`calculate_spin_pulse_phase_correction` and its constants)
> **Blocks:** Phase 3 (the data product and CDF must carry the 2D `spin_angle` this phase produces)
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): full-array numpy assertions, justify tolerances
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): `MODULE` patch constant, type annotations
> - [`phase-1-spin-pulse-phase-correction-by-epoch.md`](phase-1-spin-pulse-phase-correction-by-epoch.md): the per-epoch correction this phase applies

## Goal

`CodiceLoProcessor.process_l3b_3d_distribution_product` returns a data product whose `spin_angle` has shape `(epoch, 24)`. Each row holds the nominal DPS bin centers (L3a `spin_angle_bin` plus the fixed CoDICE spacecraft-to-instrument offset of 45.9086°) minus that epoch's spin-pulse correction, wrapped into [0, 360). The binned intensities, `spin_angle_delta`, and everything else in the product are unchanged.

## Gherkin Feature & Scenarios

```gherkin
Feature: L3b spin-angle bin centers are corrected per epoch

  Background:
    Given CodiceLoL3b3dDistributionsDependencies whose L3a direct-event data has three epochs:
      | epoch               | spin-pulse period |
      | 2026-05-13T12:00:00 | first (1.0336°)   |
      | 2026-08-01T12:00:00 | second (2.3556°)  |
      | 2026-10-15T12:00:00 | corrected (0°)    |

  Scenario: Each epoch's spin-angle bin centers are shifted by that epoch's correction
    Given the L3a spin_angle_bin is [30, 90, 170, 350]
    When CodiceLoProcessor.process_l3b_3d_distribution_product is called
    Then spin_angle on the data product has shape (3, 4)
    And the first row is [74.875, 134.875, 214.875, 34.875]
    And the second row is [73.553, 133.553, 213.553, 33.553]
    And the third row is [75.9086, 135.9086, 215.9086, 35.9086]

  Scenario: A corrected bin center that crosses below 0 degrees wraps to just under 360
    Given the L3a spin_angle_bin also includes 315, whose nominal DPS center is 0.9086
    When CodiceLoProcessor.process_l3b_3d_distribution_product is called
    Then the spin_angle for bin 315 is 359.875 in the first epoch
    And 358.553 in the second epoch
    And 0.9086 in the third epoch
```

## Affected files

### Production

- `imap_l3_processing/codice/l3/lo/codice_lo_processor.py`: import `calculate_spin_pulse_phase_correction` and use it in `process_l3b_3d_distribution_product`.

### Tests

- `tests/codice/l3/lo/test_codice_lo_processor.py`: `test_process_l3b_3d_distributions`.

## TDD steps

### 2.1 Red — Scenario: Each epoch's spin-angle bin centers are shifted by that epoch's correction

- In `test_process_l3b_3d_distributions`:
  - Give `mock_l3a_direct_event_data` an explicit `epoch=np.array([datetime(2026, 5, 13, 12), datetime(2026, 8, 1, 12), datetime(2026, 10, 15, 12)])`.
  - Keep `spin_angle_bin=np.array([30, 90, 170, 350])`.
  - Keep every other assertion the test already makes (rebin calls, geometric factors, flags, energy, `spin_angle_delta`) so the whole product is still checked.
- Replace the `expected_spin_angles` block with the explicit `(3, 4)` array from the Scenario.
- Assert with `np.testing.assert_allclose(product.spin_angle, expected_spin_angles)`. Use the default `rtol`; float rounding is the only source of difference.
- Do **not** patch `calculate_spin_pulse_phase_correction`. The real lookup keeps the assertion about behavior, and Phase 1 covers the boundary details.
- Fails: `spin_angle` is still 1D with shape `(4,)`.

### 2.2 Green

- In `process_l3b_3d_distribution_product`, compute `spin_pulse_correction = calculate_spin_pulse_phase_correction(dependencies.l3a_direct_event_data.epoch)`.
- Broadcast it against the existing nominal centers, `(spin_angle_bin + offset_degrees) % 360`, as `nominal[np.newaxis, :] - spin_pulse_correction[:, np.newaxis]`.
  - This is the minimum change. It keeps today's wrap-before-subtract ordering, which no bin in this Scenario exposes.

### 2.3 Red — Scenario: A corrected bin center that crosses below 0 degrees wraps to just under 360

- Extend the same test: change `spin_angle_bin` to `np.array([30, 90, 170, 350, 315])` and add the `315` column to `expected_spin_angles`: `[359.875, 358.553, 0.9086]`. The expected array becomes `(3, 5)`.
- Fails: with the 2.2 ordering, bin 315 gives −0.125 and −1.447 for the first two epochs.

### 2.4 Green

- Wrap after subtracting: `(spin_angle_bin[np.newaxis, :] + offset_degrees - spin_pulse_correction[:, np.newaxis]) % 360`.

### 2.5 Refactor

- If the processor method grows hard to read, pull the corrected-center calculation into a well-named private helper in `codice_lo_processor.py`. It stays covered through `process_l3b_3d_distribution_product`.
- Remove the now-unused `spin_angle=sentinel.spin_angle` from the mock if nothing reads it.

## Done criteria

- [ ] `spin_angle` on the L3b data product has shape `(n_epochs, n_bins)`: `(3, 5)` in the test, `(n_epochs, 24)` in production.
- [ ] Each row equals the nominal DPS centers minus that epoch's #215 correction, wrapped to [0, 360).
- [ ] The wrap case (bin 315) gives 359.875 / 358.553 / 0.9086.
- [ ] `spin_angle_delta` and every other field of the product are still asserted and unchanged.
- [ ] `uv run python -m unittest tests.codice.l3.lo.test_codice_lo_processor` passes.
