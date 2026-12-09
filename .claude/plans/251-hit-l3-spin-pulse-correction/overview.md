# Card 251 — HIT L3 macropixel: correct sector azimuths for the early spin pulse

## Card reference

- **Card:** 251
- **GitHub issue:** [IMAP-Science-Operations-Center/imap_L3_processing#251](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/251): "ENH - HIT L3 macropixel spin phase offset corrections"
- **Sibling cards:** [IMAP-Science-Operations-Center/imap_L3_processing#249](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/249) (CoDICE Lo, [`../249-codice-lo-l3b-spin-pulse-correction/`](../249-codice-lo-l3b-spin-pulse-correction/overview.md)) and [IMAP-Science-Operations-Center/imap_L3_processing#250](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/250) (CoDICE Hi, [`../250-codice-hi-l3b-spin-pulse-correction/`](../250-codice-hi-l3b-spin-pulse-correction/overview.md)).
- **Correction values:** Jon Niehof's 2026-11-13 comment on [IMAP-Science-Operations-Center/imap_L3_processing#215](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/215), from the corrected spacecraft spin tables `imap_2026_188_2026_189_10.spin` and `imap_2026_273_2026_274_10.spin`.

## Goal

HIT L2 `macropixel-intensity` gives 15 sector `azimuth` values, described in L2 as "Spin angle in 15 bins (0 deg. is zero of spin phase)". The sectors are timed from the spacecraft spin pulse. Until 2026-09-30 that pulse fired **early**, so the true spin phase is *smaller* than the reported one.

L3 `macropixel` builds a look direction for every (azimuth, zenith) pair in the HIT despun frame. It rotates them into the IMAP despun frame with a fixed 30° rotation, then bins intensities by pitch angle and gyrophase against MAG. Because the azimuths ignore the early pulse, every look direction is off by about 1° or 2.4°. That error matters more now that MAG DPS is corrected.

#251 prefers fixing "the unit vectors for the inclination angle" over the rotation matrix. L3 therefore subtracts the same per-epoch correction that #249 and #250 use from the azimuth, before building the sector unit vectors:

| Epoch range (UTC, time of the early spin pulse) | Subtract from azimuth |
|---|---|
| before 2026-07-08 15:50:17.173509 (all earlier data) | 1.0336° |
| 2026-07-08 15:50:17.173509 up to 2026-09-30 19:33:05.252389 | 2.3556° |
| 2026-09-30 19:33:05.252389 and later | 0° |

The correction can change within a daily file, so the azimuths become per-epoch: shape `(epoch, azimuth)` instead of `(azimuth,)`. The look directions become `(epoch, azimuth, zenith, 3)`. The output `azimuth` variable becomes record-varying and holds the corrected values, as CoDICE Lo's `spin_angle` did in #249.

### Unchanged

- The fixed 30° HIT-despun to IMAP-despun rotation (`rotate_particle_vectors_from_hit_despun_to_imap_despun`).
- `zenith`, the pitch-angle and gyrophase bin centers and deltas, the energy variables, MAG rebinning, and `hit_flags`.
- The L3 `direct-events` product. It has no directional information.

### Out of scope

- **The major version number** is set by the SDC through `--version`. This card only adds the `MODS` entry.
- **L2 azimuth correction** happens upstream in imap_processing, if at all.

## Affected areas

### Production

- `imap_l3_processing/spin_pulse_correction.py` (moved from `imap_l3_processing/codice/spin_pulse_correction.py`): the switch times, correction values, and `calculate_spin_pulse_phase_correction`, with the `CODICE_` prefix dropped.
- `imap_l3_processing/codice/l3/lo/codice_lo_processor.py` and `imap_l3_processing/codice/l3/hi/codice_hi_processor.py`: import from the new module.
- `imap_l3_processing/hit/l3/hit_processor.py`: `process_pitch_angle_product` builds per-epoch corrected azimuths and per-epoch look directions, and puts the corrected azimuths in the product.
- `imap_l3_processing/hit/l3/sectored_products/models.py`: `azimuth_label` holds sector indices.
- `imap_l3_processing/cdf/config/imap_hit_l3_macropixel_variable_attrs.yaml`: `azimuth` becomes record-varying; notes on `azimuth`, `measurement_pitch_angle`, `measurement_gyrophase`; `azimuth_label` relabelled.
- `imap_l3_processing/cdf/config/imap_hit_l3_macropixel_global_cdf_attrs.yaml`: first `MODS` entry, major version 2.

### Tests

- `tests/test_spin_pulse_correction.py` (moved from `tests/codice/test_spin_pulse_correction.py`).
- `tests/hit/l3/test_hit_processor.py` (`test_process_pitch_angle_product`).
- `tests/hit/l3/sectored_products/test_models.py` (`test_to_data_product_variables`).
- `tests/integration/test_hit_processor_integration.py` (`test_hit_macropixel_product`).

## Phase summary

| # | Gherkin Feature | Description |
|---|---|---|
| 1 | [Spin-pulse phase correction is shared by every instrument](phase-1-shared-spin-pulse-correction-at-package-root.md) | Move the lookup out of the CoDICE package to `imap_l3_processing/spin_pulse_correction.py` and drop the `CODICE_` prefix. CoDICE Lo and Hi behave the same. |
| 2 | [HIT macropixel pitch angles use per-epoch corrected azimuths](phase-2-hit-macropixel-pitch-angles-use-corrected-azimuths.md) | `process_pitch_angle_product` subtracts each epoch's correction from the azimuths, wraps to [0, 360), and computes each epoch's pitch angles and gyrophases from that epoch's look directions. |
| 3 | [HIT macropixel CDF carries a record-varying corrected azimuth](phase-3-hit-macropixel-cdf-record-varying-azimuth.md) | `azimuth` is written as `(epoch, 15)` with `DEPEND_0: epoch`. `azimuth_label` holds sector indices. The notes and the major version 2 `MODS` entry describe the correction. |

## Dependency graph

```
Phase 1  shared-spin-pulse-correction-at-package-root
   │  blocks
   ▼
Phase 2  hit-macropixel-pitch-angles-use-corrected-azimuths
   │  blocks
   ▼
Phase 3  hit-macropixel-cdf-record-varying-azimuth
```

| Phase | Depends on | Blocks |
|---|---|---|
| 1 | none | 2 |
| 2 | 1 | 3 |
| 3 | 2 | none |

## Decisions and assumptions

- **Same values as CoDICE.** Confirmed by the user. The #215 numbers come from the spacecraft spin tables. HIT's L2 azimuth is measured from the zero of spin phase, so it is timed from the same pulse. #251's note that Jon still needs "the exact offsets" is answered by reusing #215.
- **Shared module at the package root.** Chosen by the user. It sits next to `pitch_angles.py`, which HIT and CoDICE already share. The test moves to `tests/test_spin_pulse_correction.py`, next to `tests/test_pitch_angles.py`.
- **Sign, boundaries, epoch classification:** unchanged from #249. Subtract. A switch applies at and after its switch time. Each epoch is classified by its stored `epoch` value. `HitL2Data.epoch` is read with `cdf["epoch"][...]`, an object array of `datetime.datetime`, which the lookup already handles.
- **Where the correction goes.** It is subtracted from the azimuth before `get_sector_unit_vectors`, as #251 prefers. The 30° rotation matrix stays fixed. Both are rotations about z, so this gives the same look directions as changing the matrix.
- **Wrap-around:** the corrected azimuth is wrapped into [0, 360). That doesn't change the look directions. It matters because the corrected azimuth is now output, with `VALIDMIN: 0`.
- **Look-direction shape.** `get_sector_unit_vectors(zenith, azimuth)` puts zenith on a new axis, `zenith[:, np.newaxis]`, and broadcasts it against the azimuths. A 2D `(epoch, azimuth)` array would broadcast wrongly: it errors for 144 epochs and silently mixes axes for exactly 8. The processor therefore passes `corrected_azimuth[:, np.newaxis, :]`, shape `(epoch, 1, azimuth)`. The result `(epoch, zenith, azimuth, 3)` is transposed with `(0, 2, 1, 3)`. `get_sector_unit_vectors` itself is unchanged; #250 DRIFT §2 already showed it broadcasts a leading epoch axis.
- **Rotation per epoch.** `rotate_particle_vectors_from_hit_despun_to_imap_despun` loops over the first two axes, so it cannot take a 4D array. The processor calls it once per epoch, inside the existing epoch loop, with that epoch's `(azimuth, zenith, 3)` vectors. The shared function in `pitch_angles.py` is not changed.
- **Two epochs in the processor unit test.** The existing test uses two epochs with hand-written per-species fixtures. It keeps two, moved into the first two correction periods. The 0° period adds no processor branch, and the shared lookup test covers it.
- **Record-varying `azimuth`.** Chosen by the user, to match #249. `azimuth_label` cannot vary by record, so it holds the sector indices `"0"` … `"14"`, as `spin_angle_label` does for Lo.
- **`azimuth` units.** The L3 YAML has `UNITS: ' '` on `azimuth`; L2 says degrees. Phase 3 sets `UNITS: degrees` while that block is being rewritten.
- **`VAR_NOTES` text** follows #249 DRIFT §5: say the angles are corrected, without degrees or times.
- **`MODS`.** HIT macropixel has no `MODS` yet. Phase 3 adds a major version 2 entry dated on the day the YAML is written (Dec. 2026). Per #250 DRIFT §3, the `MODS` text is not asserted by tests.
- **Integration fixture.** Confirmed by the user: keep `imap_hit_l2_macropixel-intensity_20260228_v001.0002.cdf`. It has 144 epochs from 2026-02-27 23:56:09 to 2026-02-28 23:46:09, all in the first period. Its L2 `azimuth` is NRV, `[12, 36, …, 348]` (15 values), and `zenith` is NRV with 8 values.
- **Branch.** The #249 and #250 commits are on `3612-codice-spin-angle-offset` and not yet on `main`. This plan builds on them.

## Doc references

- [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): numpy assertions, `NumpyArrayMatcher`, justify tolerances, assert the full `to_data_product_variables()` list
- [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, `MODULE` patch constant, top-of-file imports
- [`.claude/rules/no-comments.md`](../../rules/no-comments.md): no code comments; explanations go in YAML `VAR_NOTES`
- [`../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md`](../249-codice-lo-l3b-spin-pulse-correction/DRIFT.md): array equality on epochs, CDF context managers, quoted YAML, `VAR_NOTES` wording, sector labels as Python strings
- [`../250-codice-hi-l3b-spin-pulse-correction/DRIFT.md`](../250-codice-hi-l3b-spin-pulse-correction/DRIFT.md): object-dtype epoch arrays, `get_sector_unit_vectors` broadcast, no tests for `MODS`
