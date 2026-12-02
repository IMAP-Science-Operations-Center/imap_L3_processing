# Drift

Deviations from the plan, recorded as they happen.

## 1. Epoch array dtype is object (Phase 2, step 2.1)

**When:** 2026-12-02
**Original plan:** Move the L3b mock test to the three Background epochs as a numpy array of `datetime`.
**What changed:** The array is built with `dtype=object`.
**Why:** `calculate_spin_pulse_phase_correction` compares epochs to `datetime` boundaries. A default `np.array` of `datetime` is `datetime64`, and that comparison raises. The Phase 1 test uses the same object dtype.

## 2. Sector-vector broadcast needed no production change (Phase 2, step 2.5)

**When:** 2026-12-02
**Original plan:** Run the Hi pitch-angle integration test, because the mocked unit test does not exercise `get_sector_unit_vectors` on a 3D spin-angle array.
**What changed:** The integration test passed with `get_sector_unit_vectors` unchanged. No case was added to `test_get_sector_unit_vectors`.
**Why:** `declinations[:, np.newaxis]` is shape `(elevation, 1)`. Numpy right-aligns that with `(epoch, elevation, spin_sector)`, so a leading epoch axis already broadcasts. A new unit case would have passed without a production change.

## 3. No tests for the MODS updates (Phase 3, steps 3.3 and 3.5)

**When:** 2026-12-02
**Original plan:** Assert the full `MODS` list in `test_codice_hi_pitch_angle` and in each species of `test_codice_lo_3d_distributions`.
**What changed:** Those assertions were not added. The major version 2 entries in `imap_codice_l3b_global_cdf_attrs.yaml` were still extended.
**Why:** The `MODS` text is metadata. A CDF round-trip of it was not worth the integration-test cost.

## 4. Lo 3d-distribution MODS wording (Phase 3, step 3.6)

**When:** 2026-12-02
**Original plan:** "Correct spin angles for the early spacecraft spin pulse; spin_angle is now record-varying and spin_angle_label holds spin sector indices."
**What changed:** The folded entry reads "Use time-dependent spin angles corrected for the early spacecraft spin pulse. Spin angle label now holds spin sector indices."
**Why:** The wording was revised while the YAML was being written. It still records the spin-pulse correction and the spin-sector label, and it drops the record-varying clause.
