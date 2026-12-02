# Drift

Deviations from the plan, recorded as they happen.

## 1. Epoch assertion uses array equality (Phase 2, step 2.1)

**When:** 2026-12-02
**Original plan:** Keep every assertion `test_process_l3b_3d_distributions` already makes, including `self.assertEqual` on `epoch`, and only replace the `expected_spin_angles` block.
**What changed:** The epoch check is `np.testing.assert_array_equal`. The epochs themselves are the three datetimes from the scenario.
**Why:** Once `epoch` is a real ndarray, `assertEqual` raises `ValueError` because numpy equality returns an array. The array assertion still checks that the product passes the input epochs through.

## 2. CDF files are opened in a context manager (Phase 3, step 3.3)

**When:** 2026-12-02
**Original plan:** Open the output with `CDF(str(expected_output_path), readonly=True)` and read `spin_angle_bin` from the L3a fixture.
**What changed:** Both the L3a fixture and the L3b output are opened with `with CDF(..., readonly=True)`.
**Why:** The other tests in this file close CDFs with a context manager. Leaving the handles open would keep the files locked on Windows.

## 3. Sector labels are Python strings (Phase 3, step 3.2)

**When:** 2026-12-02
**Original plan:** Build `spin_angle_label` with `np.arange(self.spin_angle.shape[-1]).astype(str)`.
**What changed:** The label is `np.array([str(sector) for sector in range(self.spin_angle.shape[-1])])`.
**Why:** `np.arange(...).astype(str)` is dtype `<U21`. `assert_variable_attributes` compares with `strict=True`, so that array does not equal `np.array(["0", "1", "2"])`. The list of Python strings has the same values and the dtype the test expects.

## 4. VAR_NOTES is a quoted YAML scalar (Phase 3, step 3.4)

**When:** 2026-12-02
**Original plan:** Replace `VAR_NOTES` with the spin-pulse correction sentence as written.
**What changed:** The same sentence is a double-quoted YAML string in all four species files.
**Why:** The timestamps contain colons, which an unquoted YAML scalar would treat as mapping syntax. The stored attribute text is unchanged.

## 5. VAR_NOTES omits the correction magnitudes (Phase 3, step 3.4)

**When:** 2026-12-02
**Original plan:** `VAR_NOTES` includes both correction angles and the UTC boundaries.
**What changed:** The note ends at "Corrected for the early spacecraft spin pulse." The quotes came off with the timestamps.
**Why:** The description should say that the angle is corrected, without the specific degrees or times.
