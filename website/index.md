---
title: Detecting Underground Explosions with Fiber-Optic Sensing
subtitle: ME 473 Senior Design, Group 2, The City College of New York
---

**Team:** Sammy (team lead), Ahnaf, Himi, Osman, Sofian, Mahmoud

Distributed acoustic sensing (DAS) turns a fiber-optic cable into thousands of seismic sensors, but no underground
nuclear explosion (UNE) has ever been recorded on DAS. So we asked how well a classifier trained only on seismometer
data can label DAS recordings. We trained random forests on 11 waveform features from seismometer recordings of
explosions (GTUNE) and earthquakes, with every source processed the same way (0.5-10 Hz, 20 Hz, a 60 s window with P
at 10 s), and tested them on DAS earthquakes averaged over 50 neighboring channels. On seismometers within 5°, the
model tells earthquakes from explosions 87.6% of the time, using only station-years that recorded both. On fiber, the
final model, trained on seismometer data converted to strain rate, labeled 32 of 41 Ridgecrest earthquakes correctly
(78%, 95% CI 63-88%), including all 10 events 90 km or more away, but only 4 of 11 Arcata earthquakes (36%). Close
events are where the transfer breaks down.

:::{figure} ../assets/fig_fiber_results.png
:alt: Bar chart of the share of DAS earthquakes labeled correctly
Results on fiber: the seismometer-trained model on DAS earthquakes, with Wilson 95% confidence intervals.
:::

## What's here

- **Notebooks:** DAS signal processing, the DAS pipeline on Monterey Bay, and the seismometer vs DAS feature
  comparison, shown with their saved outputs.
- **[Figures](figures.md):** every figure in the repo's `assets/` folder.
- **Code:** [github.com/wasammy/DAS-SDg2](https://github.com/wasammy/DAS-SDg2)
