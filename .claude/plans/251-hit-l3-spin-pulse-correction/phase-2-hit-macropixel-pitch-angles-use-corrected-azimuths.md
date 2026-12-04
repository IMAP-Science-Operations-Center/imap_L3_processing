# Phase 2 — HIT macropixel pitch angles use per-epoch corrected azimuths

> **Depends on:** Phase 1 (`calculate_spin_pulse_phase_correction` in `imap_l3_processing.spin_pulse_correction`)
> **Blocks:** Phase 3 (the CDF can only store a record-varying corrected `azimuth` once the product carries one)
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): `NumpyArrayMatcher` / `np.testing` for array arguments, justify tolerances, keep asserting the full product
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, top-of-file imports
> - [`phase-1-shared-spin-pulse-correction-at-package-root.md`](phase-1-shared-spin-pulse-correction-at-package-root.md): the per-epoch correction this phase applies
> - [`../250-codice-hi-l3b-spin-pulse-correction/phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md`](../250-codice-hi-l3b-spin-pulse-correction/phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md): the CoDICE Hi equivalent, including the wrap-after-subtract step
> - [`../250-codice-hi-l3b-spin-pulse-correction/DRIFT.md`](../250-codice-hi-l3b-spin-pulse-correction/DRIFT.md): epochs must be an object-dtype array of `datetime`

## Goal

`HitProcessor.process_pitch_angle_product` computes corrected azimuths per epoch: the L2 `azimuth` minus that epoch's spin-pulse correction, wrapped into [0, 360). It builds one set of sector look directions per epoch from those azimuths and the unchanged L2 `zenith`. Each epoch's particle directions are rotated into the IMAP despun frame, and that epoch's pitch angles and gyrophases are computed from them and that epoch's MAG vector. The product's `azimuth` is the `(epoch, azimuth)` corrected array. Everything else in `HitPitchAngleDataProduct` is unchanged.

## Gherkin Feature & Scenarios

```gherkin
Feature: HIT macropixel pitch angles use per-epoch corrected azimuths

  Background:
    Given HITL3SectoredDependencies whose L2 macropixel data has two epochs:
      | epoch               | spin-pulse period |
      | 2026-05-13T12:00:00 | first (1.0336°)   |
      | 2026-08-01T12:00:00 | second (2.3556°)  |
    And zenith is [45, 135]

  Scenario: Each epoch's look directions and output azimuths come from that epoch's corrected azimuths
    Given the L2 azimuth is [12, 180, 348]
    When HitProcessor.process_pitch_angle_product is called
    Then get_sector_unit_vectors is called once, with zenith and corrected azimuths of shape (2, 1, 3):
      | epoch | corrected azimuths             |
      | 1     | [10.9664, 178.9664, 346.9664]  |
      | 2     | [9.6444, 177.6444, 345.6444]   |
    And the sector vectors are transposed from (epoch, zenith, azimuth, xyz) to (epoch, azimuth, zenith, xyz)
    And rotate_particle_vectors_from_hit_despun_to_imap_despun is called once per epoch with the negated vectors of that epoch
    And calculate_pitch_angle and calculate_gyrophase are called, for each epoch, with that epoch's rotated vectors and MAG unit vector
    And the product's azimuth is the (2, 3) corrected array
    And every species' intensities, energies, measurement angles, zenith and hit_flags are as before

  Scenario: A corrected azimuth that crosses below 0 degrees wraps to just under 360
    Given the L2 azimuth is [12, 180, 1]
    When HitProcessor.process_pitch_angle_product is called
    Then the corrected azimuth for the third sector is 359.9664 in the first epoch
    And 358.6444 in the second epoch
```

## Affected files

### Production

- `imap_l3_processing/hit/l3/hit_processor.py`: import `calculate_spin_pulse_phase_correction` from `imap_l3_processing.spin_pulse_correction`; in `process_pitch_angle_product`, compute the corrected azimuths, pass them to `get_sector_unit_vectors` with an axis for zenith, change the transpose, rotate per epoch inside the loop, and put the corrected azimuths in the product.

### Tests

- `tests/hit/l3/test_hit_processor.py`: `test_process_pitch_angle_product`.

## TDD steps

### 2.1 Red — Scenario: Each epoch's look directions and output azimuths come from that epoch's corrected azimuths

In `test_process_pitch_angle_product`:

- Replace `epochs = np.array([123, 234])` with the two Background epochs, `np.array([datetime(2026, 5, 13, 12), datetime(2026, 8, 1, 12)], dtype=object)`. The object dtype matters: a default `datetime64` array cannot be compared with the `datetime` boundaries (#250 DRIFT §1). `datetime` is already imported. The per-species fixtures already have two epochs and stay as they are.
- Set real geometry on the mocked L2 data: `mock_hit_data.azimuth = np.array([12.0, 180.0, 348.0])` and `mock_hit_data.zenith = np.array([45.0, 135.0])`.
- Replace the constant `np.full((8, 15, 3), np.sqrt(1 / 3))` sector vectors with random ones, so the transpose is actually checked: `sector_vectors = np.random.default_rng(0).random((2, 2, 3, 3))` as the `get_sector_unit_vectors` return value, `(epoch, zenith, azimuth, xyz)`. Expected particle vectors are `-sector_vectors.transpose(0, 2, 1, 3)`.
- Give the rotation mock a per-epoch `side_effect`: `[sentinel.rotated_particle_vector1, sentinel.rotated_particle_vector2]`.
- Replace the `get_sector_unit_vectors` assertion:
  - `mock_get_sector_unit_vectors.assert_called_once()`.
  - `self.assertIs(mock_hit_data.zenith, ...call_args.args[0])`.
  - `np.testing.assert_allclose(...call_args.args[1], np.array([[[10.9664, 178.9664, 346.9664]], [[9.6444, 177.6444, 345.6444]]]))`. Use `assert_allclose`, not `NumpyArrayMatcher(almost_equal=True)`: `np.allclose` would broadcast a wrongly shaped `(2, 3)` argument against `(2, 1, 3)` and pass. `assert_allclose` also checks the shape. The default `rtol=1e-7` only absorbs float rounding; the smallest correction it must detect is 1.0336°.
- Replace the single rotation assertion with two: `call_count == 2`, and for each epoch `t`, `np.testing.assert_array_equal(call_args_list[t].args[0], -sector_vectors.transpose(0, 2, 1, 3)[t])`.
- Change the `calculate_pitch_angle` and `calculate_gyrophase` first-argument assertions from `sentinel.rotated_particle_vector` to `sentinel.rotated_particle_vector1` / `sentinel.rotated_particle_vector2` for epochs 1 and 2. Keep the MAG unit-vector assertions.
- Replace `self.assertIs(mock_hit_data.azimuth, saved_data_product.azimuth)` with `np.testing.assert_allclose(saved_data_product.azimuth, np.array([[10.9664, 178.9664, 346.9664], [9.6444, 177.6444, 345.6444]]))`.
- Keep every other assertion: epochs, epoch deltas, MAG rebin, all rebin calls, intensities, energies, measurement angles, `zenith` (`assertIs`), `hit_flags`, and the returned paths.
- Do **not** patch `calculate_spin_pulse_phase_correction`. The real lookup keeps this a behavioral assertion; Phase 1 covers the boundaries.
- Fails: `get_sector_unit_vectors` gets the uncorrected 1D azimuth, the rotation is called once with a 3D array, and the product `azimuth` is the L2 array.

### 2.2 Green

In `process_pitch_angle_product`:

- `spin_pulse_correction = calculate_spin_pulse_phase_correction(hit_data.epoch)`.
- `corrected_azimuth = hit_data.azimuth[np.newaxis, :] - spin_pulse_correction[:, np.newaxis]`. This is the minimum change; it does not wrap, and no angle in this Scenario needs it.
- `sector_unit_vectors = np.transpose(get_sector_unit_vectors(hit_data.zenith, corrected_azimuth[:, np.newaxis, :]), (0, 2, 1, 3))`.
- `particle_unit_vectors = -sector_unit_vectors`. Remove the rotation call before the loop.
- Inside the epoch loop, compute `rotated_particle_unit_vectors = rotate_particle_vectors_from_hit_despun_to_imap_despun(particle_unit_vectors[time_index])` and pass it to `calculate_pitch_angle` and `calculate_gyrophase`.
- Pass `azimuth=corrected_azimuth` to `HitPitchAngleDataProduct`.

### 2.3 Red — Scenario: A corrected azimuth that crosses below 0 degrees wraps to just under 360

- In the same test, change `mock_hit_data.azimuth` to `np.array([12.0, 180.0, 1.0])`.
- In both expected arrays (the `get_sector_unit_vectors` argument and the product `azimuth`), change the third value from `346.9664` / `345.6444` to `359.9664` / `358.6444`.
- Fails: with the 2.2 code the third sector is −0.0336 and −1.3556.

### 2.4 Green

- Wrap after subtracting: `corrected_azimuth = (hit_data.azimuth[np.newaxis, :] - spin_pulse_correction[:, np.newaxis]) % 360`.

### 2.5 Refactor

- If `process_pitch_angle_product` is harder to read, extract the corrected-azimuth calculation into a well-named private helper in `hit_processor.py`, for example `_correct_azimuth_for_spin_pulse(azimuth, epochs) -> np.ndarray`. It stays covered through `process_pitch_angle_product`.
- Rename locals so the epoch axis is visible, e.g. `sector_unit_vectors_by_epoch` and `particle_unit_vectors_by_epoch`.
- `test_hit_macropixel_product` (integration) is expected to fail after this phase and before Phase 3: `HitPitchAngleDataProduct` still builds `azimuth_label` with `str(float(azimuth))` for each row, which raises on a 2D `azimuth`. Phase 3 fixes the label and runs the integration test. Do not change the label here.

## Done criteria

- [ ] `get_sector_unit_vectors` receives the zenith and a `(n_epochs, 1, n_azimuths)` corrected azimuth array: `(2, 1, 3)` in the test, `(n_epochs, 1, 15)` in production.
- [ ] Each epoch's azimuths equal the L2 azimuth minus that epoch's #215 correction, wrapped to [0, 360).
- [ ] The wrap case (L2 azimuth 1) gives 359.9664 / 358.6444.
- [ ] The rotation, `calculate_pitch_angle` and `calculate_gyrophase` get the look directions of the epoch they are called for.
- [ ] The product's `azimuth` is the `(n_epochs, n_azimuths)` corrected array.
- [ ] Energies, binned intensities, measurement angles, `zenith`, `hit_flags` and the returned paths are still asserted.
- [ ] `uv run python -m unittest discover -s tests/hit -t .` passes. The integration test is checked in Phase 3.
