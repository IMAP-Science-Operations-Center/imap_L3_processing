# Phase 1 — Spin-pulse phase correction is looked up per epoch

> **Depends on:** none
> **Blocks:** Phase 2 (the processor calls `calculate_spin_pulse_phase_correction` to correct `spin_angle`)
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): assert the full output array with numpy
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, top-of-file imports
> - [`overview.md`](overview.md): source of the values and the boundary convention

## Goal

Given the epochs of an L3b product, CoDICE Lo can say how many degrees to subtract from each epoch's spin angle to correct for the early spin pulse. The switch times and values are hard-coded in `imap_l3_processing/codice/l3/lo/constants.py`, using Jon's #215 values exactly. Each switch applies at and after its switch time.

## Gherkin Feature & Scenarios

```gherkin
Feature: Spin-pulse phase correction is looked up per epoch

  Scenario Outline: Each epoch gets the correction for the spin-pulse period it falls in
    Given an epoch of <epoch> UTC
    When calculate_spin_pulse_phase_correction is called with an array containing that epoch
    Then the correction returned for that epoch is <correction> degrees

    Examples:
      | epoch                      | correction |
      | 2025-10-01T00:00:00        | 1.0336     |
      | 2026-07-08T15:50:17.173508 | 1.0336     |
      | 2026-07-08T15:50:17.173509 | 2.3556     |
      | 2026-09-30T19:33:05.252388 | 2.3556     |
      | 2026-09-30T19:33:05.252389 | 0.0        |
      | 2026-12-01T00:00:00        | 0.0        |
```

## Affected files

### Production

- `imap_l3_processing/codice/l3/lo/constants.py`: add `from datetime import datetime` and four constants:
  - `CODICE_LO_SPIN_PULSE_FIRST_CORRECTION_DEGREES = 1.0336`
  - `CODICE_LO_SPIN_PULSE_SECOND_CORRECTION_START = datetime(2026, 7, 8, 15, 50, 17, 173509)`
  - `CODICE_LO_SPIN_PULSE_SECOND_CORRECTION_DEGREES = 2.3556`
  - `CODICE_LO_SPIN_PULSE_CORRECTION_END = datetime(2026, 9, 30, 19, 33, 5, 252389)`
- `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py`: add `calculate_spin_pulse_phase_correction(epochs: np.ndarray) -> np.ndarray`.

### Tests

- `tests/codice/l3/lo/science/test_codice_lo_calculations.py`

## TDD steps

### 1.1 Red — Scenario Outline: Each epoch gets the correction for the spin-pulse period it falls in

- In `tests/codice/l3/lo/science/test_codice_lo_calculations.py`, add `test_spin_pulse_phase_correction_depends_on_spin_pulse_period_of_each_epoch`.
- Build one numpy object array of `datetime` holding all six epochs from the Examples table, in table order. Use an object array because that is the type pycdf decodes `epoch` to.
- Call `calculate_spin_pulse_phase_correction(epochs)`.
- `np.testing.assert_array_equal(result, np.array([1.0336, 1.0336, 2.3556, 2.3556, 0.0, 0.0]))`.
  - Write the expected values as literals, not as the constants, so the test pins the science values from #215.
  - Exact equality is right because the function only selects values; it does no arithmetic.
- Fails: `ImportError`, since the function doesn't exist yet.

### 1.2 Green

- Add the four constants to `constants.py`.
- Implement `calculate_spin_pulse_phase_correction` in `codice_lo_calculations.py` with `np.select`:
  - `epochs < CODICE_LO_SPIN_PULSE_SECOND_CORRECTION_START` → first correction
  - `epochs < CODICE_LO_SPIN_PULSE_CORRECTION_END` → second correction
  - default → `0.0`
- Return a float array with the same shape as `epochs`.

### 1.3 Refactor

- Confirm the constant names read clearly next to the existing `CODICE_SECOND_ERA` / `CODICE_THIRD_ERA` constants, and that `constants.py` imports only what it uses.

## Done criteria

- [ ] `constants.py` holds the switch times (to the microsecond) and the correction values exactly as in #215.
- [ ] `test_spin_pulse_phase_correction_depends_on_spin_pulse_period_of_each_epoch` passes, covering every Examples row, including the microsecond either side of each switch.
- [ ] `uv run python -m unittest tests.codice.l3.lo.science.test_codice_lo_calculations` passes.
