# Phase 2 — Hi L3b pitch angles use per-epoch corrected spin angles

> **Depends on:** Phase 1 (`calculate_spin_pulse_phase_correction` in `imap_l3_processing.codice.spin_pulse_correction`)
> **Blocks:** Phase 3 (the CDF note may only claim the correction once the processor applies it)
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): `NumpyArrayMatcher` for array arguments, justify tolerances, keep asserting the full product
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): `MODULE` patch constant, type annotations
> - [`phase-1-shared-spin-pulse-phase-correction.md`](phase-1-shared-spin-pulse-phase-correction.md): the per-epoch correction this phase applies
> - [`../249-codice-lo-l3b-spin-pulse-correction/phase-2-l3b-spin-angle-corrected-per-epoch.md`](../249-codice-lo-l3b-spin-pulse-correction/phase-2-l3b-spin-angle-corrected-per-epoch.md): the Lo equivalent, including the wrap-after-subtract step

## Goal

`CodiceHiProcessor.process_l3b` computes DPS spin angles per epoch: the L2 `spin_angle` table, transposed to `(elevation, spin_sector)`, plus the 46° spacecraft-to-instrument offset, minus that epoch's spin-pulse correction, wrapped into [0, 360). It builds one set of particle look directions per epoch from those angles, and each epoch's pitch angles and gyrophases are computed from that epoch's look directions and MAG vector. Everything else in the `CodiceHiL3PitchAngleDataProduct` is unchanged.

## Gherkin Feature & Scenarios

```gherkin
Feature: Hi L3b pitch angles use per-epoch corrected spin angles

  Background:
    Given CodicePitchAngleDependencies whose L2 sectored intensities have three epochs:
      | epoch               | spin-pulse period |
      | 2026-05-13T12:00:00 | first (1.0336°)   |
      | 2026-08-01T12:00:00 | second (2.3556°)  |
      | 2026-10-15T12:00:00 | corrected (0°)    |
    And elevation_angle is [270, 15]

  Scenario: Each epoch's sector look directions are built from that epoch's corrected spin angles
    Given the L2 spin_angles table is [[15, 45], [75, 105], [135, 165]] (spin_sector, elevation)
    When CodiceHiProcessor.process_l3b is called
    Then get_sector_unit_vectors is called once, with elevation_angle and DPS spin angles of shape (3, 2, 3):
      | epoch | DPS spin angles (elevation × spin_sector)                       |
      | 1     | [[59.9664, 119.9664, 179.9664], [89.9664, 149.9664, 209.9664]]   |
      | 2     | [[58.6444, 118.6444, 178.6444], [88.6444, 148.6444, 208.6444]]   |
      | 3     | [[61, 121, 181], [91, 151, 211]]                                 |
    And the sector vectors are transposed to (epoch, spin_sector, elevation, xyz) before being normalised
    And calculate_pitch_angle and calculate_gyrophase are called, for each epoch, with the negated unit vectors of that epoch and that epoch's MAG unit vector
    And every species' intensities for each epoch are rebinned with that epoch's pitch angles and gyrophases

  Scenario: A corrected DPS spin angle that crosses below 0 degrees wraps to just under 360
    Given the L2 spin_angles table is [[15, 45], [75, 105], [135, 314]], whose nominal DPS angle for 314 is 0
    When CodiceHiProcessor.process_l3b is called
    Then the DPS spin angle for that sector is 358.9664 in the first epoch
    And 357.6444 in the second epoch
    And 0 in the third epoch
```

## Affected files

### Production

- `imap_l3_processing/codice/l3/hi/codice_hi_processor.py`: import `calculate_spin_pulse_phase_correction` from `imap_l3_processing.codice.spin_pulse_correction`; change the DPS spin-angle calculation, the sector-vector transpose, and index the particle unit vectors by epoch inside the loop.

### Tests

- `tests/codice/l3/hi/test_codice_hi_processor.py`: `test_process_l3b_with_mocks`.

## TDD steps

### 2.1 Red — Scenario: Each epoch's sector look directions are built from that epoch's corrected spin angles

- In `test_process_l3b_with_mocks`, move from two epochs (2025-02-05, 2025-02-06) to the three Background epochs, as a numpy array of `datetime`.
- Grow every per-epoch fixture to three epochs, keeping all existing assertions so the whole product is still checked:
  - `rebinned_mag_data` and `mag_unit_vectors`: `rng.random((3, 3))`.
  - The four species intensity arrays: leading dimension 3.
  - `quality_flags`: three entries, e.g. `[2**7 | CodiceL3Flags.GAIN_TEST, 0, 0]`, and `expected_codice_flags` to match.
  - `mock_calculate_pitch_angles` / `mock_calculate_gyrophases` side effects: three sentinels each.
  - `mock_rebin_by_pitch_angle_and_gyrophase.side_effect`: twelve tuples (epoch-major, species h → he4 → cno → fe), and the `expected_rebin_calls` loop extended to three epochs. Build both with a loop over epochs instead of writing twelve literal tuples.
  - The expected binned-intensity arrays: leading dimension 3.
- Change the mock geometry shapes to the per-epoch layout:
  - `sector_vectors = rng.random((3, 2, 3, 3))`, the `get_sector_unit_vectors` return value, `(epoch, elevation, spin_sector, xyz)`.
  - `sector_unit_vectors = rng.random((3, 3, 2, 3))`, the second `calculate_unit_vector` return value, `(epoch, spin_sector, elevation, xyz)`.
- Replace the `get_sector_unit_vectors` assertion with the explicit `(3, 2, 3)` array from the Scenario table, wrapped in `NumpyArrayMatcher(..., almost_equal=True)`. The literals make the test pin the #215 values; the default `np.allclose` tolerance (about 0.004° at 360°) is only for float rounding and is far below the smallest correction it must detect, 1.0336°.
- Change the second `calculate_unit_vector` call assertion to `NumpyArrayMatcher(sector_vectors.transpose(0, 2, 1, 3))`.
- Change the `calculate_pitch_angle` and `calculate_gyrophase` assertions to one call per epoch `t` with `NumpyArrayMatcher(-1 * sector_unit_vectors[t])` and `NumpyArrayMatcher(mag_unit_vectors[t])`.
- Remove the now-unused `CODICE_INSTRUMENT_TO_SC_FRAME_SPIN_ANGLE_OFFSET` import if nothing else in the file uses it.
- Do **not** patch `calculate_spin_pulse_phase_correction`. The real lookup keeps this a behavioral assertion; Phase 1 covers the boundaries.
- Fails: `get_sector_unit_vectors` is called with the uncorrected 2D `(2, 3)` array.

### 2.2 Green

- In `process_l3b`:
  - `spin_pulse_correction = calculate_spin_pulse_phase_correction(sectored_intensities.epoch)`.
  - DPS spin angles: `((spin_angles.T + CODICE_INSTRUMENT_TO_SC_FRAME_SPIN_ANGLE_OFFSET) % 360)[np.newaxis, :, :] - spin_pulse_correction[:, np.newaxis, np.newaxis]`. This is the minimum change; it keeps today's wrap-before-subtract ordering, which no angle in this Scenario exposes.
  - `get_sector_unit_vectors(elevation_angle, dps_spin_angles).transpose(0, 2, 1, 3)`.
  - Inside the epoch loop, pass `particle_unit_vectors[time_index]` to `calculate_pitch_angle` and `calculate_gyrophase`.

### 2.3 Red — Scenario: A corrected DPS spin angle that crosses below 0 degrees wraps to just under 360

- Extend the same test: change `spin_angles` to `[[15, 45], [75, 105], [135, 314]]`, and in the expected `(3, 2, 3)` array change the last entry of each epoch's second row from `209.9664` / `208.6444` / `211` to `358.9664` / `357.6444` / `0`.
- Fails: with the 2.2 ordering, sector 314 gives −1.0336 and −2.3556 in the first two epochs.

### 2.4 Green

- Wrap after subtracting: `(spin_angles.T[np.newaxis, :, :] + CODICE_INSTRUMENT_TO_SC_FRAME_SPIN_ANGLE_OFFSET - spin_pulse_correction[:, np.newaxis, np.newaxis]) % 360`.

### 2.5 Refactor

- Rename `spin_angles_in_dps_elevation_by_spin_angle` to reflect the new leading epoch axis (e.g. `spin_angles_in_dps_by_epoch_elevation_spin_sector`), and `sector_unit` / `sector_unit_vectors` similarly if it helps.
- If `process_l3b` grows harder to read, extract the corrected-DPS-angle calculation into a well-named private helper in `codice_hi_processor.py`; it stays covered through `process_l3b`.
- Run `uv run python -m unittest tests.integration.test_codice_processor_integration.CodiceProcessorIntegration.test_codice_hi_pitch_angle`. The mocked unit test doesn't exercise the real `get_sector_unit_vectors` broadcast over a 3D spin-angle array; this run does, with 145 real epochs.

## Done criteria

- [ ] `get_sector_unit_vectors` receives a `(n_epochs, n_elevations, n_spin_sectors)` DPS spin-angle array: `(3, 2, 3)` in the test, `(n_epochs, 12, 12)` in production.
- [ ] Each epoch's DPS angles equal the L2 table (transposed) + 46° − that epoch's #215 correction, wrapped to [0, 360).
- [ ] The wrap case (L2 angle 314) gives 358.9664 / 357.6444 / 0.
- [ ] `calculate_pitch_angle` and `calculate_gyrophase` get the look directions of the epoch they are called for.
- [ ] Energies, pitch-angle and gyrophase bins and deltas, binned intensities, flags and parents are still asserted for all three epochs.
- [ ] `uv run python -m unittest tests.codice.l3.hi.test_codice_hi_processor` and the `test_codice_hi_pitch_angle` integration test pass.
