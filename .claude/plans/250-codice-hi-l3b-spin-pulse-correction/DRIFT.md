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
