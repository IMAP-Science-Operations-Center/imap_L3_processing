# Phase 3 — Hi L3b CDF notes the spin-pulse correction

> **Depends on:** Phase 2 (the Hi processor must actually apply the correction before the CDF says so). The Lo `MODS` scenario relies on the #249 Lo correction already on this branch.
> **Blocks:** none
> **Doc references:**
> - [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): CDF output assertions; YAML must match what the product claims
> - [`.claude/rules/no-comments.md`](../../rules/no-comments.md): the correction is explained in `VAR_NOTES` and `MODS`, not in code comments
> - [`phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md`](phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md): the Hi correction these notes describe
> - [`../249-codice-lo-l3b-spin-pulse-correction/phase-3-l3b-cdf-record-varying-spin-angle.md`](../249-codice-lo-l3b-spin-pulse-correction/phase-3-l3b-cdf-record-varying-spin-angle.md): the Lo CDF changes the Lo `MODS` entry describes
> - [`../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md`](../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md): §2 (CDF context managers on Windows), §4 and §5 (`VAR_NOTES` quoting and wording)

## Goal

A user reading an L3b `hi-pitch-angle` CDF can see that its pitch angles and gyrophases come from spin angles corrected for the early spacecraft spin pulse, in two places:

- **`VAR_NOTES`** on the `pitch_angle` and `gyrophase` variables. The wording follows the Lo decision in #249: it says the correction was applied, without the degrees or switch times.
- **The `MODS` global attribute.** The product already has one entry, for major version 2 (Dec. 2, 2026), which records the quality-flag pass-through. The spin-pulse correction ships in the same major version, so it is added to **that entry**, after the quality-flag sentence. No major version 3 entry is created. The multi-sentence entry follows the existing `lo-partial-densities` pattern in `imap_codice_l3a_global_cdf_attrs.yaml`.

The #249 Lo change gets the same treatment. The four L3b `lo-SPECIES-3d-distribution` products share one `MODS` list through the `lo_3d_distribution` anchor in `imap_codice_l3b_global_cdf_attrs.yaml`. Its major version 2 entry records only the `codice_flags` pass-through. It gains a sentence for the #249 spin-pulse correction, which also made `spin_angle` record-varying and changed `spin_angle_label` to spin-sector indices. Editing the anchor once updates all four species.

## Gherkin Feature & Scenarios

```gherkin
Feature: L3b CoDICE CDFs note the spin-pulse correction

  Scenario: The Hi pitch-angle and gyrophase variables say they use corrected spin angles
    Given the L2 hi-sectored file for 2026-01-20 and the matching MAG L1d and L2 norm-dsrf files
    When the CoDICE L3b hi-pitch-angle job runs
    Then the output CDF's pitch_angle VAR_NOTES is "Calculated from spin angles corrected for the early spacecraft spin pulse."
    And the output CDF's gyrophase VAR_NOTES is the same sentence

  Scenario: The Hi major version 2 modification note describes the spin-pulse correction
    Given the L2 hi-sectored file for 2026-01-20 and the matching MAG L1d and L2 norm-dsrf files
    When the CoDICE L3b hi-pitch-angle job runs
    Then the output CDF's MODS global attribute has exactly one entry
    And that entry is "Major version 2, Dec. 2, 2026 - Pass through quality flags from level 2. Correct spin angles for the early spacecraft spin pulse before calculating pitch angle and gyrophase."

  Scenario: The Lo 3d-distribution major version 2 modification note describes the spin-pulse correction
    Given the L3a lo-direct-events file for 2026-05-04 and its ancillary files
    When the CoDICE L3b lo-SPECIES-3d-distribution job runs for each of hplus, heplus, heplusplus and oplus6
    Then each output CDF's MODS global attribute has exactly one entry
    And that entry is "Major version 2, Dec. 2, 2026 - Add codice_flags variable, passed through from L3a direct events. Correct spin angles for the early spacecraft spin pulse; spin_angle is now record-varying and spin_angle_label holds spin sector indices."
```

## Affected files

### Production

- `imap_l3_processing/cdf/config/imap_codice_l3b_hi-pitch-angle_variable_attrs.yaml`: add `VAR_NOTES` to the `pitch_angle` and `gyrophase` blocks.
- `imap_l3_processing/cdf/config/imap_codice_l3b_global_cdf_attrs.yaml`:
  - extend the major version 2 `MODS` entry under `imap_codice_l3b_hi-pitch-angle`;
  - extend the major version 2 `MODS` entry in the `lo_3d_distribution` anchor.

### Tests

- `tests/integration/test_codice_processor_integration.py`: `test_codice_hi_pitch_angle` and `test_codice_lo_3d_distributions`.

## TDD steps

### 3.1 Red — Scenario: The Hi pitch-angle and gyrophase variables say they use corrected spin angles

- In `test_codice_hi_pitch_angle`, after the existence check and still inside `mock_imap_data_access`, open the output with `with CDF(str(expected_output_path), readonly=True) as cdf:` (`CDF` is already imported; the context manager keeps the file unlocked on Windows, per #249 DRIFT §2).
- Assert:
  - `self.assertEqual("Calculated from spin angles corrected for the early spacecraft spin pulse.", cdf["pitch_angle"].attrs["VAR_NOTES"])`
  - the same for `cdf["gyrophase"].attrs["VAR_NOTES"]`
- Fails: `KeyError`, since neither variable has `VAR_NOTES`.

### 3.2 Green

- In `imap_codice_l3b_hi-pitch-angle_variable_attrs.yaml`, add `VAR_NOTES: Calculated from spin angles corrected for the early spacecraft spin pulse.` to the `pitch_angle` and `gyrophase` blocks. The sentence has no colons, so it can stay an unquoted scalar; quote it only if the YAML loader disagrees.
- Leave `pitch_angle_delta`, `gyrophase_delta`, and the label variables unchanged.

### 3.3 Red — Scenario: The Hi major version 2 modification note describes the spin-pulse correction

- In the same `with CDF(...)` block, assert the whole attribute, not a substring, so the test also proves no extra entry was added:
  - `self.assertEqual(["Major version 2, Dec. 2, 2026 - Pass through quality flags from level 2. Correct spin angles for the early spacecraft spin pulse before calculating pitch angle and gyrophase."], list(cdf.attrs["MODS"]))`
  - `list(...)` is how a multi-entry global attribute reads back from pycdf; a probe CDF written with a two-item `MODS` list read back as `list(cdf.attrs["MODS"]) == [entry1, entry2]`.
- Fails: the single entry currently ends at "Pass through quality flags from level 2."

### 3.4 Green

- In `imap_codice_l3b_global_cdf_attrs.yaml`, extend the existing folded entry so it reads:

  ```yaml
  imap_codice_l3b_hi-pitch-angle:
    ...
    MODS:
      - >-
        Major version 2, Dec. 2, 2026 - Pass through quality flags from level 2.
        Correct spin angles for the early spacecraft spin pulse before calculating pitch angle and gyrophase.
  ```

  The `>-` folded scalar joins the lines with one space and drops the trailing newline, giving exactly the string the test expects (checked with `yaml.safe_load`).

### 3.5 Red — Scenario: The Lo 3d-distribution major version 2 modification note describes the spin-pulse correction

- In `test_codice_lo_3d_distributions`, inside the existing per-species `with CDF(str(expected_output_path), readonly=True) as cdf:` block, add:
  - `self.assertEqual(["Major version 2, Dec. 2, 2026 - Add codice_flags variable, passed through from L3a direct events. Correct spin angles for the early spacecraft spin pulse; spin_angle is now record-varying and spin_angle_label holds spin sector indices."], list(cdf.attrs["MODS"]))`
- Because the assertion runs in the `subTest` for each species, it proves the anchor reaches all four products.
- Fails: the single entry currently ends at "passed through from L3a direct events."

### 3.6 Green

- In `imap_codice_l3b_global_cdf_attrs.yaml`, change the `lo_3d_distribution` anchor's one-line entry into a folded entry:

  ```yaml
  lo_3d_distribution: &lo_3d_distribution
    Data_level: "3b"
    MODS:
      - >-
        Major version 2, Dec. 2, 2026 - Add codice_flags variable, passed through from L3a direct events.
        Correct spin angles for the early spacecraft spin pulse; spin_angle is now record-varying
        and spin_angle_label holds spin sector indices.
  ```

  This parses to exactly the string in 3.5 (checked with `yaml.safe_load`). The semicolon is safe in a folded scalar; no line contains `: `.
- Leave the four species blocks alone; they already merge the anchor with `<<: *lo_3d_distribution`.

### 3.7 Refactor

- Re-read both `VAR_NOTES` blocks to confirm the sentence is identical in each.
- Confirm both `MODS` entries keep the "Major version 2, Dec. 2, 2026 - " prefix format used by the other CoDICE entries, and use "Correct spin angles for the early spacecraft spin pulse" as the shared opening of the new sentence.

## Done criteria

- [ ] `test_codice_hi_pitch_angle` passes and asserts both `VAR_NOTES` and the full `MODS` list.
- [ ] `test_codice_lo_3d_distributions` passes for all four species and asserts the full `MODS` list.
- [ ] The `hi-pitch-angle` and `lo_3d_distribution` `MODS` each have one major version 2 entry covering both the flag pass-through and the spin-pulse correction.
- [ ] `uv run python -m unittest discover -s tests/codice -t .` and `uv run python -m unittest tests.integration.test_codice_processor_integration` pass.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` are clean.
