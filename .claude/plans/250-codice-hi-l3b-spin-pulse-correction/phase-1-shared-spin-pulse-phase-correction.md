# Phase 1 — Spin-pulse phase correction is shared by CoDICE Lo and Hi

> **Depends on:** none
> **Blocks:** Phase 2 (the Hi processor imports `calculate_spin_pulse_phase_correction` from the shared module)
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): no redundant tests; assert the full output array with numpy
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, top-of-file imports, no transitional comments
> - [`overview.md`](overview.md): why the correction is spacecraft-wide
> - [`../249-codice-lo-l3b-spin-pulse-correction/phase-1-spin-pulse-phase-correction-by-epoch.md`](../249-codice-lo-l3b-spin-pulse-correction/phase-1-spin-pulse-phase-correction-by-epoch.md): the lookup being moved

## Goal

Any CoDICE processor can get the per-epoch spin-pulse correction from `imap_l3_processing.codice.spin_pulse_correction`. The four switch-time and value constants live in that module without the `LO_` prefix, and `calculate_spin_pulse_phase_correction` moves there unchanged. The Lo L3b product is unaffected: the Lo processor imports the function from its new home, and its existing tests pass without changes.

This is a move, not new behavior. The #249 test moves with the code; no new test is added.

## Gherkin Feature & Scenarios

```gherkin
Feature: Spin-pulse phase correction is shared by CoDICE Lo and Hi

  Scenario Outline: The shared lookup gives each epoch the correction for its spin-pulse period
    Given an epoch of <epoch> UTC
    When imap_l3_processing.codice.spin_pulse_correction.calculate_spin_pulse_phase_correction is called with an array containing that epoch
    Then the correction returned for that epoch is <correction> degrees

    Examples:
      | epoch                      | correction |
      | 2025-10-01T00:00:00        | 1.0336     |
      | 2026-07-08T15:50:17.173508 | 1.0336     |
      | 2026-07-08T15:50:17.173509 | 2.3556     |
      | 2026-09-30T19:33:05.252388 | 2.3556     |
      | 2026-09-30T19:33:05.252389 | 0.0        |
      | 2026-12-01T00:00:00        | 0.0        |

  Scenario: The Lo L3b spin angles are unchanged by the move
    Given the CodiceLoL3b3dDistributionsDependencies used by test_process_l3b_3d_distributions
    When CodiceLoProcessor.process_l3b_3d_distribution_product is called
    Then spin_angle is the same (3, 5) corrected array #249 asserts
```

## Affected files

### Production

- `imap_l3_processing/codice/spin_pulse_correction.py` (new):
  - `from datetime import datetime` and `import numpy as np`
  - `CODICE_SPIN_PULSE_FIRST_CORRECTION_DEGREES = 1.0336`
  - `CODICE_SPIN_PULSE_SECOND_CORRECTION_START = datetime(2026, 7, 8, 15, 50, 17, 173509)`
  - `CODICE_SPIN_PULSE_SECOND_CORRECTION_DEGREES = 2.3556`
  - `CODICE_SPIN_PULSE_CORRECTION_END = datetime(2026, 9, 30, 19, 33, 5, 252389)`
  - `calculate_spin_pulse_phase_correction(epochs: np.ndarray) -> np.ndarray`
- `imap_l3_processing/codice/l3/lo/constants.py`: remove the four `CODICE_LO_SPIN_PULSE_*` constants; the import goes back to `from datetime import date`.
- `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py`: remove `calculate_spin_pulse_phase_correction` and the four constant imports.
- `imap_l3_processing/codice/l3/lo/codice_lo_processor.py`: import `calculate_spin_pulse_phase_correction` from `imap_l3_processing.codice.spin_pulse_correction`.

### Tests

- `tests/codice/test_spin_pulse_correction.py` (new): `TestSpinPulseCorrection.test_spin_pulse_phase_correction_depends_on_spin_pulse_period_of_each_epoch`.
- `tests/codice/l3/lo/science/test_codice_lo_calculations.py`: remove the moved test and the `calculate_spin_pulse_phase_correction` import.
- `tests/codice/l3/lo/test_codice_lo_processor.py`: no change. `test_process_l3b_3d_distributions` uses the real lookup, so it covers the second Scenario.

## TDD steps

### 1.1 Red — Scenario Outline: The shared lookup gives each epoch the correction for its spin-pulse period

- Create `tests/codice/test_spin_pulse_correction.py` with a `unittest.TestCase` subclass.
- Move `test_spin_pulse_phase_correction_depends_on_spin_pulse_period_of_each_epoch` there verbatim from `test_codice_lo_calculations.py`, importing `calculate_spin_pulse_phase_correction` from `imap_l3_processing.codice.spin_pulse_correction`.
  - Keep the six-epoch object array and the literal expected values `[1.0336, 1.0336, 2.3556, 2.3556, 0.0, 0.0]`, so the test still pins the #215 numbers rather than the constants.
- Delete the original test and its import from `test_codice_lo_calculations.py` in the same step, so the behavior is tested in exactly one place.
- Fails: `ModuleNotFoundError`, since `imap_l3_processing.codice.spin_pulse_correction` doesn't exist.

### 1.2 Green

- Create `imap_l3_processing/codice/spin_pulse_correction.py` holding the four renamed constants and the function body moved unchanged from `codice_lo_calculations.py` (the `np.select` over the two switch times, default `0.0`).
- Remove the function and its constant imports from `codice_lo_calculations.py`, and the constants from `lo/constants.py`.
- Point the import in `codice_lo_processor.py` at the new module.

### 1.3 Red/Green check — Scenario: The Lo L3b spin angles are unchanged by the move

- Run `uv run python -m unittest tests.codice.l3.lo.test_codice_lo_processor` and `uv run python -m unittest discover -s tests/codice -t .`. They should pass with no test edits; a failure means the move changed behavior or left a stale import.

### 1.4 Refactor

- `grep -rn "CODICE_LO_SPIN_PULSE" imap_l3_processing tests` returns nothing.
- `lo/constants.py` imports only `date` again.
- `uv run ruff check .` reports no unused imports in the touched files.

## Done criteria

- [ ] `imap_l3_processing/codice/spin_pulse_correction.py` holds the switch times (to the microsecond), the correction values, and `calculate_spin_pulse_phase_correction`, with type annotations.
- [ ] The correction test lives only in `tests/codice/test_spin_pulse_correction.py` and passes for every Examples row.
- [ ] `test_process_l3b_3d_distributions` passes unchanged.
- [ ] No `CODICE_LO_SPIN_PULSE_*` names remain.
- [ ] `uv run python -m unittest discover -s tests/codice -t .` and `uv run ruff check .` pass.
