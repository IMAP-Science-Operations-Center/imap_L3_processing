# Card 250 — CoDICE Hi L3b: correct pitch-angle look directions for the early spin pulse

## Card reference

- **Card:** 250
- **GitHub issue:** [IMAP-Science-Operations-Center/imap_L3_processing#250](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/250): "ENH - CoDICE Hi spin phase offset fixes"
- **Sibling card:** [IMAP-Science-Operations-Center/imap_L3_processing#249](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/249), the CoDICE Lo version, planned in [`../249-codice-lo-l3b-spin-pulse-correction/`](../249-codice-lo-l3b-spin-pulse-correction/overview.md).
- **Correction values:** Jon Niehof's 2026-11-13 comment on [IMAP-Science-Operations-Center/imap_L3_processing#215](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/215), taken from the corrected spacecraft spin tables `imap_2026_188_2026_189_10.spin` and `imap_2026_273_2026_274_10.spin`.

## Goal

CoDICE Hi sectors are timed from the spacecraft spin pulse. Until 2026-09-30 that pulse fired **early**, so the true spin phase is *smaller* than the reported one. L3b `hi-pitch-angle` takes the L2 `hi-sectored` `spin_angle` table, shifts it into the DPS frame, builds a look direction for every (spin sector, elevation) pair, and bins intensities by pitch angle and gyrophase against MAG. Because the spin angles ignore the early pulse, every look direction is rotated by about 1° or 2.4°. That error grows in importance once MAG L2 is corrected.

#250 decides: "Do the correction here, i.e. change the spin angle before shifting to DPS and then MAG." L3b therefore subtracts the same per-epoch correction that #249 introduced for Lo:

| Epoch range (UTC, time of the early spin pulse) | Subtract from spin angle |
|---|---|
| before 2026-07-08 15:50:17.173509 (all earlier data) | 1.0336° |
| 2026-07-08 15:50:17.173509 up to 2026-09-30 19:33:05.252389 | 2.3556° |
| 2026-09-30 19:33:05.252389 and later | 0° |

Since the correction can change within a daily file, the DPS spin angles, and so the sector look directions, become per-epoch: shape `(epoch, spin_sector, elevation, 3)` instead of `(spin_sector, elevation, 3)`.

### Reuse of #249

#249 put `calculate_spin_pulse_phase_correction` and its four `CODICE_LO_SPIN_PULSE_*` constants in the Lo package. The values come from the spacecraft spin tables, not from anything Lo-specific, so Phase 1 moves them to a shared `imap_l3_processing/codice/spin_pulse_correction.py` and drops the `LO_` prefix. Both Lo and Hi then import from there. The behavior and the boundary convention are unchanged.

### Unchanged

- The L3a `hi-direct-events` product, including `spin_angle` and `spin_sector`. #250: "do not edit this, `spin_angle` is relative to pulse, not specific geometry."
- The binning itself, the pitch-angle and gyrophase bin centers and deltas, the energy variables, and the quality flags.
- The L3b `hi-pitch-angle` CDF has no `spin_angle` variable, so no variable becomes record-varying.

### Out of scope

- **The major version bump** is set by the SDC through `--version` and tracked in #215.
- **L2 `spin_angle` correction** happens upstream in imap_processing.
- **The Hi spacecraft-to-instrument offset.** Hi uses the fixed `CODICE_INSTRUMENT_TO_SC_FRAME_SPIN_ANGLE_OFFSET = 46.0` from `lo/constants.py`; Lo uses the SPICE-derived 45.9086. That difference predates this card and is not touched here.

## Affected areas

### Production

- `imap_l3_processing/codice/spin_pulse_correction.py` (new): shared switch times, correction values, and `calculate_spin_pulse_phase_correction`.
- `imap_l3_processing/codice/l3/lo/constants.py`: the four `CODICE_LO_SPIN_PULSE_*` constants move out.
- `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py`: `calculate_spin_pulse_phase_correction` moves out.
- `imap_l3_processing/codice/l3/lo/codice_lo_processor.py`: imports the function from the shared module.
- `imap_l3_processing/codice/l3/hi/codice_hi_processor.py`: `process_l3b` builds per-epoch corrected DPS spin angles and per-epoch particle look directions.
- `imap_l3_processing/cdf/config/imap_codice_l3b_hi-pitch-angle_variable_attrs.yaml`: `VAR_NOTES` on `pitch_angle` and `gyrophase`.
- `imap_l3_processing/cdf/config/imap_codice_l3b_global_cdf_attrs.yaml`: the major version 2 `MODS` entries for `hi-pitch-angle` and for the `lo_3d_distribution` anchor (the #249 Lo products) also describe the spin-pulse correction.

### Tests

- `tests/codice/test_spin_pulse_correction.py` (new): receives the moved correction test.
- `tests/codice/l3/lo/science/test_codice_lo_calculations.py`: loses the moved test and its import.
- `tests/codice/l3/hi/test_codice_hi_processor.py` (`test_process_l3b_with_mocks`)
- `tests/integration/test_codice_processor_integration.py` (`test_codice_hi_pitch_angle`, `test_codice_lo_3d_distributions`)

## Phase summary

| # | Gherkin Feature | Description |
|---|---|---|
| 1 | [Spin-pulse phase correction is shared by CoDICE Lo and Hi](phase-1-shared-spin-pulse-phase-correction.md) | Move the #249 lookup and constants to `imap_l3_processing/codice/spin_pulse_correction.py`; Lo keeps its behavior. |
| 2 | [Hi L3b pitch angles use per-epoch corrected spin angles](phase-2-hi-l3b-pitch-angles-use-corrected-spin-angles.md) | `process_l3b` subtracts each epoch's correction before shifting to DPS, and computes pitch angle and gyrophase from that epoch's look directions. |
| 3 | [Hi L3b CDF notes the spin-pulse correction](phase-3-hi-l3b-cdf-notes-spin-pulse-correction.md) | `pitch_angle` and `gyrophase` carry a `VAR_NOTES` saying they come from corrected spin angles, and the major version 2 `MODS` entries of both the Hi pitch-angle and the #249 Lo 3d-distribution products describe the correction alongside the flag pass-through. |

## Dependency graph

```
Phase 1  shared-spin-pulse-phase-correction
   │  blocks
   ▼
Phase 2  hi-l3b-pitch-angles-use-corrected-spin-angles
   │  blocks
   ▼
Phase 3  hi-l3b-cdf-notes-spin-pulse-correction
```

| Phase | Depends on | Blocks |
|---|---|---|
| 1 | none | 2 |
| 2 | 1 | 3 |
| 3 | 2 | none |

## Decisions and assumptions

- **Same values as Lo.** Jon's #215 numbers come from the spacecraft spin tables and apply to any instrument synced to the spin pulse. His 2026-11-17 note that SWE is unaffected *because* it has a free-running sector clock supports this. CoDICE Hi is synced to the pulse like Lo.
- **Shared module.** Chosen by the user over importing the Lo function into Hi directly.
- **Sign, boundaries, epoch classification:** unchanged from #249. Subtract; a switch applies at and after its switch time; each epoch is classified by its stored `epoch` value.
- **Wrap-around:** the DPS spin angle is wrapped into [0, 360) *after* subtracting the correction, matching the final Lo implementation. Today Hi wraps right after adding the 46° offset.
- **Epoch type:** `CodiceHiL2SectoredIntensitiesData.epoch` is read with `cdf["epoch"][...]`, a numpy object array of `datetime.datetime`, the same type the shared lookup already handles for Lo.
- **Look-direction shape.** `get_sector_unit_vectors` (HIT's `sectored_products_algorithms.py`) already broadcasts a 3D `(epoch, elevation, spin_sector)` spin-angle array against the 1D elevation array, returning `(epoch, elevation, spin_sector, 3)`. It is reused as is; only the transpose in the processor changes from `(1, 0, 2)` to `(0, 2, 1, 3)`.
- **Integration fixture:** `imap_codice_l2_hi-sectored_20260120_v003.cdf` has 145 epochs on 2026-01-20, all in the first period. Its L2 `spin_angle` is NRV with shape `(12 spin sectors, 12 elevations)`.
- **`VAR_NOTES` text** follows #249 DRIFT §5: say the angles are corrected, without degrees or times.
- **`MODS`.** The correction ships in the same major version 2 (Dec. 2, 2026) as the quality-flag pass-through, so it extends that one entry instead of adding a major version 3 entry. The same goes for the four Lo 3d-distribution products from #249: their shared `lo_3d_distribution` anchor's entry gains the correction, the record-varying `spin_angle`, and the sector-index `spin_angle_label`. The Lo change is folded into this card at the user's request.
- **Branch.** The #249 commits (`4a8c7b78`, `dd77d9b2`, `fb592212`) are on `3612-codice-spin-angle-offset` and not yet on `main`. This plan builds on them.

## Doc references

- [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): numpy assertions, `NumpyArrayMatcher`, justify tolerances
- [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, `MODULE` patch constant, top-of-file imports
- [`.claude/rules/no-comments.md`](../../rules/no-comments.md): no code comments; explanations go in YAML `VAR_NOTES`
- [`../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md`](../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md): lessons from #249 (array-equality on epochs, CDF context managers, quoted YAML, `VAR_NOTES` wording)
