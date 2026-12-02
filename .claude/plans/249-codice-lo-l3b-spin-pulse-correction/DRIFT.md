# Drift

Deviations from the plan, recorded as they happen.

## 1. Epoch assertion uses array equality (Phase 2, step 2.1)

**When:** 2026-12-02
**Original plan:** Keep every assertion `test_process_l3b_3d_distributions` already makes, including `self.assertEqual` on `epoch`, and only replace the `expected_spin_angles` block.
**What changed:** The epoch check is `np.testing.assert_array_equal`. The epochs themselves are the three datetimes from the scenario.
**Why:** Once `epoch` is a real ndarray, `assertEqual` raises `ValueError` because numpy equality returns an array. The array assertion still checks that the product passes the input epochs through.
