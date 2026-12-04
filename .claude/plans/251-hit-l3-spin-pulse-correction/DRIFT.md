# Drift

Deviations from the plan, recorded as they happen.

## 1. One expected corrected-azimuth array (Phase 2, step 2.1)

**When:** 2026-12-04
**Original plan:** Assert the `(2, 1, 3)` look-direction azimuth and the product `(2, 3)` azimuth as two separate literals.
**What changed:** The test builds one `(2, 3)` array and passes `corrected_azimuth[:, np.newaxis, :]` to the look-direction assertion.
**Why:** Both assertions pin the same angles. One array keeps the wrap edit in step 2.3 from updating only one of them. `assert_allclose` still checks the `(2, 1, 3)` shape.

## 2. Corrected azimuth stays inline (Phase 2, step 2.5)

**When:** 2026-12-04
**Original plan:** Extract `_correct_azimuth_for_spin_pulse` if `process_pitch_angle_product` is harder to read.
**What changed:** The subtraction and `% 360` stay inline. Locals were renamed to `sector_unit_vectors_by_epoch` and `particle_unit_vectors_by_epoch`.
**Why:** The calculation is two lines and has one caller. A helper would only restate that expression.
