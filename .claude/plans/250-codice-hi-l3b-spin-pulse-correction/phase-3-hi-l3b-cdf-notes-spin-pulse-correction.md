# Phase 3 — Hi L3b CDF notes the spin-pulse correction

> **Depends on:** Phase 2 (the processor must actually apply the correction before the CDF says so)
> **Blocks:** none
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): CDF output assertions; YAML must match what the product claims
> - [`.claude/rules/no-comments.md`](../../rules/no-comments.md): the correction is explained in `VAR_NOTES`, not in code comments
> - [`phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md`](phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md): the correction this note describes
> - [`../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md`](../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md): §2 (CDF context managers on Windows), §4 and §5 (`VAR_NOTES` quoting and wording)

## Goal

A user reading an L3b `hi-pitch-angle` CDF can see that its pitch angles and gyrophases were computed from spin angles corrected for the early spacecraft spin pulse. The `pitch_angle` and `gyrophase` variables gain a `VAR_NOTES` saying so. The wording follows the Lo decision in #249: it states that the correction was applied, without the degrees or switch times.

## Gherkin Feature & Scenarios

```gherkin
Feature: Hi L3b CDF notes the spin-pulse correction

  Scenario: A processed Hi pitch-angle CDF says its angles use corrected spin angles
    Given the L2 hi-sectored file for 2026-01-20 and the matching MAG L1d and L2 norm-dsrf files
    When the CoDICE L3b hi-pitch-angle job runs
    Then the output CDF's pitch_angle VAR_NOTES is "Calculated from spin angles corrected for the early spacecraft spin pulse."
    And the output CDF's gyrophase VAR_NOTES is the same sentence
```

## Affected files

### Production

- `imap_l3_processing/cdf/config/imap_codice_l3b_hi-pitch-angle_variable_attrs.yaml`: add `VAR_NOTES` to the `pitch_angle` and `gyrophase` blocks.

### Tests

- `tests/integration/test_codice_processor_integration.py`: `test_codice_hi_pitch_angle`.

## TDD steps

### 3.1 Red — Scenario: A processed Hi pitch-angle CDF says its angles use corrected spin angles

- In `test_codice_hi_pitch_angle`, after the existence check and still inside `mock_imap_data_access`, open the output with `with CDF(str(expected_output_path), readonly=True) as cdf:` (`CDF` is already imported; the context manager keeps the file unlocked on Windows, per #249 DRIFT §2).
- Assert:
  - `self.assertEqual("Calculated from spin angles corrected for the early spacecraft spin pulse.", cdf["pitch_angle"].attrs["VAR_NOTES"])`
  - the same for `cdf["gyrophase"].attrs["VAR_NOTES"]`
- Fails: `KeyError`, since neither variable has `VAR_NOTES`.

### 3.2 Green

- In `imap_codice_l3b_hi-pitch-angle_variable_attrs.yaml`, add `VAR_NOTES: Calculated from spin angles corrected for the early spacecraft spin pulse.` to the `pitch_angle` and `gyrophase` blocks. The sentence has no colons, so it can stay an unquoted scalar; quote it only if the YAML loader disagrees.
- Leave `pitch_angle_delta`, `gyrophase_delta`, and the label variables unchanged.

### 3.3 Refactor

- Re-read both blocks to confirm the sentence is identical in each.

## Done criteria

- [ ] `test_codice_hi_pitch_angle` passes and asserts both `VAR_NOTES`.
- [ ] `uv run python -m unittest discover -s tests/codice -t .` and `uv run python -m unittest tests.integration.test_codice_processor_integration` pass.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` are clean.
