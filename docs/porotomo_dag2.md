# PoroTomo DAS and the DAG-2 explosion

**The event.** USGS nn00670843, ML 2.3 "explosion", 2018-12-19 18:45:57.208 UTC, Yucca Flat, NTS (37.1124°N,
116.0632°W). It is DAG-2 of the Source Physics Experiment Phase II: an underground chemical explosion, about 50 t
TNT-equivalent of nitromethane at 299.8 m depth. It is underground but chemical, not nuclear.

**The array.** PoroTomo horizontal DAS at Brady Hot Springs, NV (GDR submission 1517, CC BY 4.0), 394 km (3.54°) from
DAG-2, inside the 1.8-5° training range. 1000 Hz, 3136 channels, 1.021 m spacing, 10 m gauge length. iasp91 Pn arrives at
18:46:53.42 UTC. We used the six 30 s files from P-60 s to P+90 s (`data/porotomo/`, not in Git).

Caveats:

- **Units not stated.** The files say `UnitOfMeasure = NaN`. Silixa iDAS normally records strain rate, but the files
  don't confirm it.
- **No 2018 channel coordinates.** The 2018 bounding box is the whole 2016 cable. GDR 829 has 2016 coordinates, but
  nothing maps the 2018 channels onto them, so channels are taken in fiber order.

## Frozen result: not detected, not scored

Run with `scripts/porotomo_inspect.py`, using the same rules as Ridgecrest and Arcata.

- **Onset check:** no onset found near the catalog P, so DAG-2 fails the strict rule.
- **Block rule:** 3 of 62 blocks pass at P. At no-signal times before P with a similar number of comparison windows
  (26-41), 0-3 blocks pass. So those 3 are what noise produces.
- **Classifier:** not run.

## Exploratory check (not part of the frozen results)

Run with `scripts/porotomo_explore.py`; figure `assets/fig_porotomo_dag2_exploratory.png`.

**Method.** SNR is the RMS in a fixed window divided by the median of same-length windows over the pre-P noise. The
95th percentile of those noise windows is shown for comparison.

- **P window:** -1 to +5 s around iasp91 P.
- **Lg window:** the arrivals at group velocities of 3.6 to 3.2 km/s.
- **f-k filter:** keeps apparent velocities above 3 km/s along the fiber. That holds whatever the cable's shape, so no
  coordinates are needed. Because a plain channel stack is only the k = 0 part, which the filter always keeps, the
  filtered data are summarized with an energy (incoherent) stack instead.

| Measure | Band | SNR at P | SNR at Lg | Noise 95th (P / Lg) |
|---|---|---|---|---|
| DAS array stack | 0.5-2 Hz | 1.22 | 1.27 | 1.22 / 1.12 |
| DAS array stack | 1-4 Hz | 1.22 | 1.73 | 1.36 / 1.30 |
| DAS array stack | 2-8 Hz | 1.15 | 1.26 | 1.21 / 1.20 |
| DAS energy stack | 0.5-2 Hz | 1.15 | 1.03 | 1.05 / 1.03 |
| DAS energy stack | 1-4 Hz | 1.19 | 1.00 | 1.18 / 1.14 |
| DAS energy stack | 2-8 Hz | 1.08 | 0.98 | 1.20 / 1.16 |
| DAS f-k > 3 km/s, energy stack | 0.5-2 Hz | 1.29 | 1.22 | 1.16 / 1.09 |
| DAS f-k > 3 km/s, energy stack | 1-4 Hz | 1.36 | 1.27 | 1.64 / 1.48 |
| DAS f-k > 3 km/s, energy stack | 2-8 Hz | 1.11 | 1.02 | 1.20 / 1.12 |
| NN.PAH seismometer (409 km) | 0.5-2 Hz | 0.66 | 0.98 | 1.45 / 1.20 |
| NN.PAH seismometer (409 km) | 1-4 Hz | 0.79 | **2.05** | 1.08 / 1.07 |
| NN.PAH seismometer (409 km) | 2-8 Hz | 1.04 | **1.40** | 1.12 / 1.03 |

**Reading.**

- **DAS:** nothing clearly stands out at P or Lg, so no classifier was run.
  - The only DAS value well past its noise 95th percentile is the plain stack at Lg in 1-4 Hz (1.73 vs 1.30). It comes
    from a narrowband burst near 3.5-4 Hz. The same kind of burst appears at about 50-55 s and 100-104 s after the
    origin, outside both windows, so it is local noise, likely from the geothermal plant, not Lg.
  - The f-k filter removes 97% of the per-channel noise energy (it is mostly slow, local waves) but brings out no
    arrival.
- **NN.PAH:** the nearest public seismometer, 34 km from the cable and 409 km from DAG-2, shows no P but a weak Lg
  (SNR 2.05 in 1-4 Hz, noise 95th 1.07).

**Conclusion.** DAG-2 was at the edge of what a single broadband station 400 km away records, and below what this DAS
array records.
