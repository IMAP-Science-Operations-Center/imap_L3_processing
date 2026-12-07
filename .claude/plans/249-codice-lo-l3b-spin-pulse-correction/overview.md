# Card 249 — CoDICE Lo L3b: correct 3D-distribution spin angles for the early spin pulse

## Card reference

- **Card:** 249
- **GitHub issue:** [IMAP-Science-Operations-Center/imap_L3_processing#249](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/249): "ENH - CoDICE Lo spin phase offset fixes"
- **Correction values:** Jon Niehof's 2026-11-13 comment on [IMAP-Science-Operations-Center/imap_L3_processing#215](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/215), taken from the corrected spin tables `imap_2026_188_2026_189_10.spin` and `imap_2026_273_2026_274_10.spin`.
- **Background:** upstream [IMAP-Science-Operations-Center/imap_processing#3649](https://github.com/IMAP-Science-Operations-Center/imap_processing/issues/3649) and [#3561](https://github.com/IMAP-Science-Operations-Center/imap_processing/issues/3561).

## Goal

CoDICE Lo assigns each event to one of 24 spin sectors, timed from the spacecraft spin pulse. Until 2026-09-30 that pulse fired **early**, so the true spin phase is *smaller* than the reported one. The `spin_angle` bin centers in the L3b `lo-SPECIES-3d-distribution` products ignore this, so they are about 1° or 2.4° off.

Following the decision in #249 ("Apply time-dependent correction here, do not update direct events"), L3b now applies the correction itself, from hard-coded dates and values in `imap_l3_processing/codice/l3/lo/constants.py`:

| Epoch range (UTC, time of the early spin pulse) | Subtract from `spin_angle` |
|---|---|
| before 2026-07-08 15:50:17.173509 (all earlier data) | 1.0336° |
| 2026-07-08 15:50:17.173509 up to 2026-09-30 19:33:05.252389 | 2.3556° |
| 2026-09-30 19:33:05.252389 and later | 0° |

Because a daily file can straddle a switch time, `spin_angle` becomes record-varying, with shape `(epoch, 24)`. Its label variable `spin_angle_label` stays non-record-varying and now holds the spin-sector indices `"0"` … `"23"`.

### Unchanged

- Events are still binned by integer `spin_sector`. Spin angle carries no information finer than the sector.
- The L3a `lo-direct-events` product, including `spin_angle_bin`, is untouched.
- `spin_angle_delta` is unchanged. Sector widths don't depend on when the pulse fired.
- `rgfo_spin_sector`, `half_spin_per_esa_step`, geometric factors, and the azimuth-to-elevation rebinning are all relative to the spin pulse, so they are unaffected.

### Out of scope

- **The major version bump** is set by the SDC through `--version` and tracked in #215. No code in this repo is involved.
- **L2 `spin_angle` correction** happens upstream in imap_processing.

## Affected areas

### Production

- `imap_l3_processing/codice/l3/lo/constants.py`: switch times and correction values.
- `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py`: new `calculate_spin_pulse_phase_correction`.
- `imap_l3_processing/codice/l3/lo/codice_lo_processor.py`: `process_l3b_3d_distribution_product` builds the `(epoch, 24)` corrected `spin_angle`.
- `imap_l3_processing/codice/l3/lo/models.py`: `CodiceLoL3b3dDistributionDataProduct` gets the spin-sector-index `spin_angle_label`.
- `imap_l3_processing/cdf/config/imap_codice_l3b_lo-{hplus,heplus,heplusplus,oplus6}-3d-distribution_variable_attrs.yaml`: `spin_angle` RV + `DEPEND_0`, `VAR_NOTES`, `spin_angle_label` CATDESC.

### Tests

- `tests/codice/l3/lo/science/test_codice_lo_calculations.py`
- `tests/codice/l3/lo/test_codice_lo_processor.py` (`test_process_l3b_3d_distributions`)
- `tests/codice/l3/lo/test_models.py` (`test_codice_lo_3d_distributions_data_product`)
- `tests/integration/test_codice_processor_integration.py` (`test_codice_lo_3d_distributions`)

## Phase summary

| # | Gherkin Feature | Description |
|---|---|---|
| 1 | [Spin-pulse phase correction is looked up per epoch](phase-1-spin-pulse-phase-correction-by-epoch.md) | Hard-coded switch times and values, plus a function that returns the degrees to subtract for each epoch. |
| 2 | [L3b spin-angle bin centers are corrected per epoch](phase-2-l3b-spin-angle-corrected-per-epoch.md) | The processor produces a `(epoch, 24)` `spin_angle`: nominal DPS centers minus each epoch's correction, wrapped to [0, 360). |
| 3 | [L3b CDFs carry a record-varying spin angle](phase-3-l3b-cdf-record-varying-spin-angle.md) | Data product labels sectors 0–23, the YAMLs make `spin_angle` RV, and the written CDF holds the corrected values. |

## Dependency graph

```
Phase 1  spin-pulse-phase-correction-by-epoch
   │  blocks
   ▼
Phase 2  l3b-spin-angle-corrected-per-epoch
   │  blocks
   ▼
Phase 3  l3b-cdf-record-varying-spin-angle
```

| Phase | Depends on | Blocks |
|---|---|---|
| 1 | none | 2 |
| 2 | 1 | 3 |
| 3 | 2 | none |

## Decisions and assumptions

- **Values and times** are Jon's #215 numbers, exactly as given. The switch times are given to the microsecond, in UTC.
- **The first period covers all data before 2026-07-08 15:50:17.173509.** There is no earlier start date.
- **Sign:** the correction is subtracted. The spin pulse came early, so the true phase is smaller.
- **Boundaries:** a switch applies at and after its switch time (`epoch >= switch` takes the newer value). Each epoch is classified by the value of its `epoch` variable as stored.
- **Wrap-around:** the result is wrapped into [0, 360) *after* subtracting. Today the processor wraps before adding anything, so this order is new.
- **`spin_angle_label`** holds spin-sector indices `"0"` … `"23"` and stays NRV. A label pointer to a record-varying variable is avoided.
- **Epoch type:** `CodiceLoDirectEventData.epoch` is a numpy object array of `datetime.datetime`, as decoded by pycdf. The 2026-05-04 fixture has 10 epochs, all in the first period.

## Doc references

- [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): numpy assertions, full-array assertions, data-product variable lists with matching YAML
- [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): type annotations, `MODULE` patch constant, top-of-file imports
- [`.claude/rules/no-comments.md`](../../rules/no-comments.md): no code comments; explanations go in YAML `VAR_NOTES`
