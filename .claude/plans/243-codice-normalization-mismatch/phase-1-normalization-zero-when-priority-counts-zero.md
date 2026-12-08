# Phase 1 — CoDICE Lo normalization is zero for bins with direct events but no priority counts

> **Depends on:** none
> **Blocks:** none
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md) — test quality rules
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md) — agent guidelines
> - [`.claude/rules/no-comments.md`](../../rules/no-comments.md) — no code comments
> - [`overview.md`](overview.md) — root-cause evidence from the 2026-06-13 data and the decisions behind the rule

## Goal

`calculate_normalization_factor` returns 0 for a bin whose priority counts are 0, even when direct events landed in it. Today such a bin gets `max(1, 0 / DE) = 1`, which disagrees with SwRI at energy step 0, sectors 0 and 12. Bins with priority counts > 0 keep `max(1, counts / DE)`, and bins with counts > 0 but no direct events stay `NaN`. `lookup_normalization_per_event` indexes the normalization array, so the events in those bins then get `normalization_per_event = 0` and add nothing to the L3b Lo 3D distributions.

## Gherkin Feature & Scenarios

```gherkin
Feature: CoDICE Lo normalization is zero for bins with direct events but no priority counts

  Background:
    Given priority counts shaped (2 epochs, 7 priorities, 128 ESA steps, 12 spin sectors)
    And a direct-event buffer of 15 events per epoch and priority

  Scenario: A bin with direct events but zero priority counts has zero normalization
    Given priority 0 of epoch 0 has 0 counts at ESA step 0, spin sector 0
    And 3 direct events for epoch 0, priority 0 at ESA step 0 in spin sectors 0, 12 and 0
    When calculate_normalization_factor is called
    Then the normalization for epoch 0, priority 0, ESA step 0 is 0 in spin sectors 0 and 12
    And every other bin is 0

  Scenario: A bin with fewer priority counts than direct events is floored at 1
    Given priority 0 of epoch 0 has 1 count at ESA step 0, spin sector 0
    And 2 direct events for epoch 0, priority 0 at ESA step 0 in spin sectors 0 and 12
    When calculate_normalization_factor is called
    Then the normalization for epoch 0, priority 0, ESA step 0 is 1 in spin sectors 0 and 12
    And every other bin is 0
```

The second Scenario is current behavior, already covered by `test_calculate_normalization_factor_floor_is_one`. That test also puts a zero-count bin with a direct event at sector 2 and asserts 1 there, which is the behavior this phase removes. The phase narrows that test to the floor case so the zero-count case is specified in one place only.

## Affected files

### Production

- `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py`: `calculate_normalization_factor`.

### Tests

- `tests/codice/l3/lo/science/test_codice_lo_calculations.py`: add `test_normalization_factor_is_zero_when_priority_counts_zero_and_direct_events_present`; narrow `test_calculate_normalization_factor_floor_is_one`.

## TDD steps

### 1.1 Red — Scenario: A bin with direct events but zero priority counts has zero normalization

In `tests/codice/l3/lo/science/test_codice_lo_calculations.py`, next to the other `calculate_normalization_factor` tests:

1. Add `test_normalization_factor_is_zero_when_priority_counts_zero_and_direct_events_present`, using the same layout as `test_calculate_normalization_factor_floor_is_one`:
   - `priority_counts = np.zeros((2, 7, 128, 12))`, with nothing set.
   - `num_events[0, 0] = 3`, `spin_sectors[0, 0, :3] = [0, 12, 0]`, `energy_steps[0, 0, :3] = [0, 0, 0]`. These are plain `int` arrays, as in the neighboring tests.
   - Call `calculate_normalization_factor(priority_counts, num_events, energy_steps, spin_sectors)`.
   - Assert the whole result with `np.testing.assert_array_equal(result, np.zeros((2, 7, 128, 24)))`. That covers sectors 0 and 12, which hold direct events, and every other bin.
2. Narrow `test_calculate_normalization_factor_floor_is_one` to the floor case only:
   - Remove the `priority_counts[0, 0, 0, 2] = 0.0` line and the sector-2 direct event. Set `num_events[0, 0] = 2` and `spin_sectors[0, 0, :2] = [0, 12]`, so the only populated bin has 1 count and 2 direct events.
   - Drop the four spot-check `assertEqual` lines, which are redundant with the full-array assertion. Assert `expected[0, 0, 0, (0, 12)] = 1.0` with `np.testing.assert_array_equal(result, expected)`.
3. Run the module:
   ```
   uv run python -m unittest tests.codice.l3.lo.science.test_codice_lo_calculations
   ```
   The new test fails: sectors 0 and 12 of epoch 0, priority 0, step 0 are 1.0, not 0.0. The narrowed floor test passes.

### 1.2 Green — zero priority counts give zero normalization

In `calculate_normalization_factor`, zero every bin whose numerator is 0 after the floor is applied, whether or not it has direct events:

```python
has_direct_events = denominator != 0
output = np.zeros_like(division_result)
output[has_direct_events] = np.maximum(1.0, division_result[has_direct_events])
output[numerator == 0] = 0.0
output[~has_direct_events & (numerator != 0)] = np.nan
return output
```

`NaN` priority counts (fill) are not equal to 0, so bins with fill and direct events stay `np.maximum(1.0, NaN) = NaN`, as before. Run the module again: all `calculate_normalization_factor` and `lookup_normalization_per_event` tests pass.

### 1.3 Refactor

- `output[numerator == 0] = 0.0` replaces the old `(denominator == 0) & (numerator == 0)` line, so there is a single zero-count rule. Confirm no line duplicates it.
- Keep the type annotations on the signature unchanged. Add no comments.
- Run the CoDICE unit tests, the CoDICE integration test and the linters:
  ```
  uv run python -m unittest discover -s tests/codice -t .
  uv run python -m unittest tests.integration.test_codice_processor_integration
  uv run ruff check .
  uv run ruff format --check .
  ```
  The 2026-03-07 integration inputs have no zero-count bins with direct events, so `test_codice_lo_direct_events` and `test_codice_lo_3d_distributions` must pass unchanged. If they don't, stop and investigate rather than updating expectations.

### 1.4 Verify against the reported day (manual, not committed)

`run_local_input_data/codice_lo_20260613/` is git-ignored and holds the 2026-06-13 SDC inputs (L1a `lo-sw-priority` / `lo-nsw-priority` v001.0003, L2 `lo-direct-events` v001.0004) and the SDC L3a `lo-direct-events` v001.0007. With a throwaway script in the session scratchpad, recompute `normalization` with the new `calculate_normalization_factor` (aligning priority counts as `process_l3a_direct_event_data_product` does), flip it on axis 2, and compare it to the SDC file with fill mapped to `NaN`:

- exactly 110 bins differ, all at output `energy_bin` index 127 (internal energy step 0), spin sector 0 or 12, with SDC value 1.0 and new value 0.0;
- every other bin matches, including the 8 bins with 0 < counts < DE, which stay 1.0;
- `normalization_per_event` differs only for events whose bin changed, and those are now 0.0.

## Done criteria

- [ ] `test_normalization_factor_is_zero_when_priority_counts_zero_and_direct_events_present` exists, asserts the full result array, and passes. (Scenario: A bin with direct events but zero priority counts has zero normalization.)
- [ ] `test_calculate_normalization_factor_floor_is_one` covers only the 0 < counts < DE bin, asserts the full result array, and passes. (Scenario: A bin with fewer priority counts than direct events is floored at 1.)
- [ ] `test_calculate_normalization_factor`, `test_normalization_factor_is_fill_when_priority_nonzero_and_direct_zero` and `test_lookup_normalization_per_event` pass unchanged.
- [ ] `calculate_normalization_factor` has one zero-count rule (`numerator == 0` → 0) and no comments.
- [ ] CoDICE unit tests and `tests.integration.test_codice_processor_integration` pass with no expectation changes.
- [ ] `ruff check` and `ruff format --check` are clean.
- [ ] The manual 2026-06-13 comparison shows exactly the 110 reported bins changing from 1 to 0 and nothing else.
