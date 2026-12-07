# Fiber explosion data search

Search by Sofian Belghiti and Mahmoud Zaghloul, Fall 2026.

**Goal.** Find a real fiber (DAS) recording of an explosion to test the classifier on. No nuclear explosion has ever been
recorded on fiber, so the closest stand-in is a chemical, mining or quarry blast. To be usable, a recording had to meet
three requirements:

1. **Underground**, like a nuclear test. Surface blasts send much of their energy into the air.
2. **Detectable on the cable**, at a distance the model was trained for.
3. **Public**: downloadable without a request or data agreement.

**Where we looked.** Zenodo, the DOE Geothermal Data Repository (GDR), OSTI, and PubDAS (Spica et al., 2023), plus
published studies of explosions recorded on DAS: the Source Physics Experiment at the Nevada National Security Site, the
New Mexico chemical explosion campaigns, Penn State's mining blast study, and the papers in the team folder
(Mellors et al., 2021; Viens et al., 2025).

## Search log

| Candidate | What it recorded | Distance to fiber | Public? | Outcome |
|---|---|---|---|---|
| PoroTomo DAG-2, Nevada (GDR 1517) | Underground chemical explosion, about 50 t at 300 m depth, ML 2.3 | 394 km | Yes | Tested; not detected ([porotomo_dag2.md](porotomo_dag2.md)) |
| Ridgecrest quarry blasts (SCEDC continuous archive) | 5 largest cataloged blasts, M1.8-2.1, one quarry | About 68 km | Yes | Tested; not detected, signal ratio about 1.0 ([ridgecrest_continuous.md](ridgecrest_continuous.md)) |
| Viens et al. (2025), New Mexico (Zenodo 14889856) | 10 surface chemical explosions, 1 t and 10 t | About 10 km | Yes | Inspected, not scored: surface blasts, far outside training conditions |
| Advisor's Alaska road-construction blasts | Blasts on an offshore fiber | 10 km and up | No | Requested; not available in time |
| SPE DAG series near-field DAS, Nevada | 4 buried chemical explosions, 0.9-51 t | 80 m to 2 km | No | No public DAS release found (IRIS holds the seismometer data only) |
| PubDAS FORESEE, Pennsylvania | Several hundred quarry blasts, 2019 | 15 to 84 km | Yes | Catalog searched for blasts near the cable (`scripts/catalog_scan.py`); data not downloaded |
| PubDAS Stanford-1-Campus | Quarry blasts and earthquakes | Not reported | Yes | Catalog searched for blasts near the cable (`scripts/catalog_scan.py`); data not downloaded |
| PubDAS LaFarge-Conco mine, Illinois | 2 blasts inside an underground mine | Under 1 km | Yes | Not tested: far closer than the training data, and only 2 events |
| Penn State mining blast study | 269 blasts at two mines, recorded on FORESEE | Not stated | Partly | Blasts from Apr 2019 to Mar 2020 are in PubDAS FORESEE; later ones are not public |

## Result

No candidate met all three requirements. The buried, public explosion (DAG-2) was too small and too far to detect, the
public blasts close enough to detect were at the surface, and the best near-field recordings are not public. The
detection checks point to a limit of roughly M3 within about 100 km for these cables.

This is why the explosion tests use GTUNE nuclear explosion recordings converted to strain rate (Test 5). Getting a real
close-range underground explosion recorded on fiber is the main next step for anyone continuing this work.

## References

- Kratt, C., et al. (2018). PoroTomo: Horizontal DAS Measurements During an M 2.3 Explosion. Geothermal Data
  Repository. doi:10.15121/2318905
- Viens, L., et al. (2025). Rapid and Temporary Deployment of Fiber-Optic Arrays to Measure Surface Chemical Explosion
  Series with DAS. Seismological Research Letters. doi:10.1785/0220250039. Data: doi:10.5281/zenodo.14889856
- Spica, Z. J., et al. (2023). PubDAS: A PUBlic Distributed Acoustic Sensing Datasets Repository for Geosciences.
  Seismological Research Letters, 94(2A), 983-998. doi:10.1785/0220220279
- Data Release Report for the Source Physics Experiment Phase II: DAG-1 through DAG-4. DOE/NV/03624--1220 (OSTI 1825534).
- Mellors, R. J., et al. (2021). Modeling Subsurface Explosions Recorded on a Distributed Fiber Optic Sensor. JGR: Solid
  Earth. doi:10.1029/2021JB022690
