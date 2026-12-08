# Card 243 — CoDICE Lo L3a: normalization is 0 for bins with direct events but no priority counts

## Card reference

- **Card:** 243
- **GitHub issue:** [IMAP-Science-Operations-Center/imap_L3_processing#243](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing/issues/243): "BUG - CoDICE mismatch in normalization_per_event"
- **Reported by:** Michael Starkey (SwRI). On 2026-06-13, SDC `normalization` is 1 where SwRI's is 0, only at `esa_step = 0` and spin sectors 0 and 12, and only some of the time. `normalization_per_event` inherits the mismatch.

## Goal

`calculate_normalization_factor` in `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py` computes, for each (epoch, priority, energy step, spin sector) bin:

- `max(1, priority_counts / DE_count)` when the bin has at least one direct event,
- `0` when the bin has neither priority counts nor direct events,
- `NaN` (fill) when it has priority counts but no direct events.

A bin with direct events but **zero** priority counts gets `max(1, 0) = 1`. SwRI gives 0. After this card, such a bin has normalization **0**. Its direct events then get `normalization_per_event = 0` through the existing `lookup_normalization_per_event`, so they add nothing to the L3b Lo 3D distributions, which is SwRI's behavior.

### Root cause, confirmed against 2026-06-13 data

Recomputing L3a from the SDC inputs (L1a `lo-sw-priority` / `lo-nsw-priority` v001.0003, L2 `lo-direct-events` v001.0004) reproduces the SDC L3a `lo-direct-events` v001.0007 `normalization` and `normalization_per_event` exactly. In that data:

- 110 bins have priority counts of 0 and at least one direct event. **All** of them are at energy step 0 and spin sector 0 or 12, in 19 of 350 epochs. That is exactly the reported mismatch.
- `normalization` is written with the energy axis flipped (`np.flip(normalization, axis=2)`), so in the output CDF these bins sit at `energy_bin` index 127. `normalization_per_event` is per event and is not flipped.
- Everywhere else the ratio is at least 1. 99.99% of bins with direct events have priority counts ≥ DE count: on 06/13 the median is 1.0 and the max 1.016; on 03/07 the 95th percentile is 2.5 and the max 45.
- The 2026-03-07 integration-test inputs have **no** such bins, so the existing integration expectations do not change.

### Decisions

- **Rule:** only bins with priority counts of exactly 0 change, to 0. Bins with 0 < counts < DE count stay floored at 1. There are 8 such bins on 06/13, in the same energy step 0, sector 0/12 location.
- **No quality flag** for the affected events. They contribute 0 to L3b, as in SwRI's data.
- **No metadata change:** no `MODS` entry and no `VAR_NOTES` on `normalization` / `normalization_per_event`.

### Unchanged

- Bins with priority counts > 0 and direct events: `max(1, counts / DE)`.
- Bins with priority counts > 0 and no direct events: `NaN` (fill).
- Bins with priority fill (`NaN` counts) and direct events: `NaN`.
- `lookup_normalization_per_event`, the `priority_missing_mask` zeroing in `CodiceLoProcessor.process_l3a_direct_event_data_product`, the energy-axis flip on output, and all CDF attributes.

### Out of scope

- **Why direct events land at energy step 0, sector 0/12 with zero priority counts.** On 06/13 the affected epochs are 0, 5, 10, … 60 and then 60–66. In them, 181 direct events are tagged energy step 0 and sector 0 while the priority counters read 0. NSO is set in 339 of 350 epochs, so it does not explain which epochs are affected. This looks like an upstream (L1a/L2 or instrument) timing artifact to report to the CoDICE team, not something L3 should fix.

## Affected areas

### Production

- `imap_l3_processing/codice/l3/lo/science/codice_lo_calculations.py`: `calculate_normalization_factor`.

### Tests

- `tests/codice/l3/lo/science/test_codice_lo_calculations.py`: a new zero-count test, plus `test_calculate_normalization_factor_floor_is_one`, which today asserts the old behavior for a zero-count bin.

## Phase summary

| # | Gherkin Feature | Description |
|---|---|---|
| 1 | [CoDICE Lo normalization is zero for bins with direct events but no priority counts](phase-1-normalization-zero-when-priority-counts-zero.md) | `calculate_normalization_factor` returns 0 for bins with zero priority counts, whether or not they have direct events. The floor of 1 applies only when priority counts are > 0. |

## Dependency graph

```
Phase 1 — normalization-zero-when-priority-counts-zero   (no dependencies, blocks nothing)
```

## Doc references

- [`.claude/rules/test-quality-coverage.md`](../../rules/test-quality-coverage.md): test quality rules, numpy assertions, no regression pins.
- [`.claude/rules/agent-guidelines.md`](../../rules/agent-guidelines.md): fail explicitly, type annotations, no linter overrides.
- [`.claude/rules/no-comments.md`](../../rules/no-comments.md): no code comments.
