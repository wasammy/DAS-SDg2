# Ridgecrest continuous DAS: quarry blasts and far earthquakes

**Data.** SCEDC continuous DAS, Ridgecrest to Inyokern (`s3://scedc-pds/Ridgecrest_DAS/SEG-Y/hourly/`): 909 hourly
SEG-Y files, 4.5 GB each, 2020-06-20 to 07-29, with 51 hours missing from 06-23 on. Each trace is one channel for the
hour (250 Hz, little-endian float32). That makes any window a fixed byte range, so events are cut with HTTP range
requests (`scripts/ridgecrest_continuous.py`), not whole files. A converted window is 55 MB. The catalog comes from
`scripts/catalog_scan.py` (ComCat + SCEDC; `data/catalogs/catalog_scan.csv`, not in Git).

## Conversion and validation

The SEG-Y holds the time integral of the event-file quantity. Its derivative matches the event file for ci39493944 at
r = 0.999 / 0.996 (1-10 Hz, same `das_info` channels, zero lag). Validation was run on ci39493944 with the unchanged
`stack_checks` and `predict_das.block_features`. The target was the ratio at P within ±10% of the event file.

| Method | Ratio at P | Best fake | Onset | Blocks | Strict rule |
|---|---|---|---|---|---|
| Event file | 76.31 | 1.07 | 46.0 s | 23 | pass |
| Gradient + anti-alias resample | 135.75 | 1.17 | 45.9 s | same 23 | pass |
| **Gradient + sample-dropping (adopted)** | **93.30** | 1.12 | 46.0 s | same 23 | pass |
| First difference + sample-dropping | 55.25 | 1.09 | 46.0 s | same 23 | pass |

- **No method hit the ±10% target.** All four give the same decision, blocks, onset and features (medians within ~1%).
- **The adopted method runs about 1.22× the event-file ratio.** So each strict-rule result is reported both raw and
  with the ratio at P divided by 1.22.
- **Cross-check:** 15 of the far earthquakes below also exist as event files. The corrected decision agrees with the
  event-file decision for 14 of them. The 15th, ci39494008, has a 43%-zero-filled event file, while the continuous
  data is complete.

## The 5 largest quarry blasts: none detected (no scoring)

The 5 largest catalog quarry blasts within 200 km (M1.78-2.13) all come from one site about 68 km from the cable.

| Event | M | Ratio at P | ÷ 1.22 | Best fake | Onset | Blocks |
|---|---|---|---|---|---|---|
| ci39285063 | 2.13 | 1.01 | 0.83 | 1.04 | none | 0 / 23 |
| ci39492192 | 2.01 | 1.02 | 0.83 | 1.11 | none | 0 / 23 |
| ci39271703 | 1.97 | 1.00 | 0.82 | 1.13 | none | 0 / 23 |
| ci39283503 | 1.89 | 1.02 | 0.83 | 1.08 | none | 0 / 23 |
| ci38610386 | 1.78 | 0.98 | 0.80 | 1.09 | none | 0 / 23 |

No signal at P, raw or corrected. The catalogued explosions near this cable are too small to record.

## Far earthquakes: M ≥ 3 at 90-555 km, run once

The 76 catalog earthquakes break down as follows:

| Outcome | Events |
|---|---|
| Already among the 41 | 8 |
| No data (hour file missing) | 4 |
| Converted | 64 |
| Scored (passes the strict rule raw and after ÷1.22) | 1 |

**Window rule (fixed before running):** iasp91 P − 45 s to P + 75 s, so P sits where it did for the 41's far events.
Same strict rule, same blocks, same median-over-blocks scoring with the frozen strain-rate v2 ensemble.

| | Scored | Labeled EQ | Wilson 95% CI |
|---|---|---|---|
| 90-200 km | 1 | 1 (ci39494008, M4.59, 93 km, P(UNE) 0.317, 23 blocks) | 20.7-100% |
| > 200 km | 0 | - | - |

**Not scored (63 of the 64 converted):**

| Reason | Events |
|---|---|
| No onset found | 51 |
| Onset more than 2 s from P | 7 |
| Ratio below 1.2× best fake (raw) | 4 |
| Passes raw, fails after ÷1.22 | 1 (ci38603762, M3.67, 93 km: 1.52 raw, 1.24 corrected, 1.26 needed) |

- **Beyond 200 km nothing is detected.** That includes the M4.2-4.5 events at about 280 km in western Nevada. Their
  ratio at P is about 1.0 and their envelope peaks fall at random times.
- **Per-event results** are in `data/predictions/ridgecrest_continuous_far_srv2.csv` (not in Git).

**Conclusion.** The continuous archive adds one usable far earthquake: one the event dataset lost to a data gap, and
it is labeled correctly. Beyond about 100 km this cable doesn't record M3-4.5 events well enough to pass the strict
rule, and the catalogued quarry blasts are invisible. The 41-event result stands as the Ridgecrest test set.
