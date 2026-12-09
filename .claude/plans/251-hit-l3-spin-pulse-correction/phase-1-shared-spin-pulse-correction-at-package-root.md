# Phase 1 — Spin-pulse phase correction is shared by every instrument

> **Depends on:** none
> **Blocks:** Phase 2 (the HIT processor imports `calculate_spin_pulse_phase_correction` from the package-root module)
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): no redundant tests; assert the full output array with numpy
> - [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, top-of-file imports, no transitional comments
> - [`overview.md`](overview.md): why the correction applies to any instrument timed from the spin pulse
> - [`../250-codice-hi-l3b-spin-pulse-correction/phase-1-shared-spin-pulse-phase-correction.md`](../250-codice-hi-l3b-spin-pulse-correction/phase-1-shared-spin-pulse-phase-correction.md): the previous move of the same code, from Lo to `codice/`

## Goal

Any processor can get the per-epoch spin-pulse correction from `imap_l3_processing.spin_pulse_correction`, next to the shared `imap_l3_processing.pitch_angles`. The four constants lose the `CODICE_` prefix: `SPIN_PULSE_FIRST_CORRECTION_DEGREES`, `SPIN_PULSE_SECOND_CORRECTION_START`, `SPIN_PULSE_SECOND_CORRECTION_DEGREES`, `SPIN_PULSE_CORRECTION_END`. `calculate_spin_pulse_phase_correction` moves unchanged. CoDICE Lo and Hi import it from the new module, and their tests pass without edits.

This is a move, not new behavior. The existing test moves with the code; no new test is added.

## Gherkin Feature & Scenarios

```gherkin
Feature: Spin-pulse phase correction is shared by every instrument

  Scenario Outline: The package-root lookup gives each epoch the correction for its spin-pulse period
    Given an epoch of <epoch> UTC
    When imap_l3_processing.spin_pulse_correction.calculate_spin_pulse_phase_correction is called with an array containing that epoch
    Then the correction returned for that epoch is <correction> degrees

    Examples:
      | epoch                      | correction |
      | 2025-10-01T00:00:00        | 1.0336     |
      | 2026-07-08T15:50:17.173508 | 1.0336     |
      | 2026-07-08T15:50:17.173509 | 2.3556     |
      | 2026-09-30T19:33:05.252388 | 2.3556     |
      | 2026-09-30T19:33:05.252389 | 0.0        |
      | 2026-12-01T00:00:00        | 0.0        |

  Scenario: CoDICE Lo and Hi L3b spin angles are unchanged by the move
    Given the dependencies used by test_process_l3b_3d_distributions and test_process_l3b_with_mocks
    When the CoDICE Lo and Hi L3b processors run
    Then they produce the same corrected spin angles and look directions #249 and #250 assert
```

## Affected files

### Production

- `imap_l3_processing/spin_pulse_correction.py` (moved from `imap_l3_processing/codice/spin_pulse_correction.py`, with `git mv` so history follows): rename the four constants.
- `imap_l3_processing/codice/spin_pulse_correction.py`: removed by the move.
- `imap_l3_processing/codice/l3/lo/codice_lo_processor.py`: import from `imap_l3_processing.spin_pulse_correction`.
- `imap_l3_processing/codice/l3/hi/codice_hi_processor.py`: import from `imap_l3_processing.spin_pulse_correction`.

### Tests

- `tests/test_spin_pulse_correction.py` (moved from `tests/codice/test_spin_pulse_correction.py` with `git mv`).
- `tests/codice/l3/lo/test_codice_lo_processor.py` and `tests/codice/l3/hi/test_codice_hi_processor.py`: no change. Both use the real lookup, so they cover the second Scenario.

## TDD steps

### 1.1 Red — Scenario Outline: The package-root lookup gives each epoch the correction for its spin-pulse period

- `git mv tests/codice/test_spin_pulse_correction.py tests/test_spin_pulse_correction.py`.
- Change its import to `from imap_l3_processing.spin_pulse_correction import calculate_spin_pulse_phase_correction`.
- Keep the six-epoch object array and the literal expected values `[1.0336, 1.0336, 2.3556, 2.3556, 0.0, 0.0]`, so the test pins the #215 numbers rather than the constants.
- Fails: `ModuleNotFoundError`, since `imap_l3_processing.spin_pulse_correction` doesn't exist.

### 1.2 Green

- `git mv imap_l3_processing/codice/spin_pulse_correction.py imap_l3_processing/spin_pulse_correction.py`.
- Rename the four constants to drop `CODICE_`, inside the module and in the `np.select` body.
- Point the imports in `codice_lo_processor.py` and `codice_hi_processor.py` at `imap_l3_processing.spin_pulse_correction`.

### 1.3 Red/Green check — Scenario: CoDICE Lo and Hi L3b spin angles are unchanged by the move

- Run `uv run python -m unittest tests.test_spin_pulse_correction` and `uv run python -m unittest discover -s tests/codice -t .`. They should pass with no test edits. A failure means the move changed behavior or left a stale import.

### 1.4 Refactor

- `grep -rn "CODICE_SPIN_PULSE\|codice.spin_pulse_correction" imap_l3_processing tests` returns nothing.
- `uv run ruff check .` and `uv run ruff format --check .` are clean for the touched files.

## Done criteria

- [ ] `imap_l3_processing/spin_pulse_correction.py` holds `SPIN_PULSE_FIRST_CORRECTION_DEGREES`, `SPIN_PULSE_SECOND_CORRECTION_START`, `SPIN_PULSE_SECOND_CORRECTION_DEGREES`, `SPIN_PULSE_CORRECTION_END` and the type-annotated `calculate_spin_pulse_phase_correction`.
- [ ] `imap_l3_processing/codice/spin_pulse_correction.py` no longer exists.
- [ ] The correction test lives only in `tests/test_spin_pulse_correction.py` and passes for every Examples row.
- [ ] `uv run python -m unittest discover -s tests/codice -t .` passes with no CoDICE test edits.
- [ ] No `CODICE_SPIN_PULSE_*` names or `codice.spin_pulse_correction` imports remain.
