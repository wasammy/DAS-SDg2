"""Localization experiment: distance and origin time from S-P on the detected 50-channel blocks of the strict-rule
Ridgecrest (41) and Arcata (11) events, compared to the catalog. Fixed rules, run once:
  P pick = existing observed onset (stack_checks onset_s).
  S pick = first time after P+0.5 s where the Hilbert envelope of the 0.5-10 Hz block reaches 50% of its maximum
           in P+0.5 to P+30 s, median across detected blocks. This onset rule replaced the first plan (envelope
           maximum in P+1 to P+40 s) before any localization run, since the envelope peak trails S by 2-4 s.
  Distance = TauP iasp91 distance whose S-P matches, source depth fixed at 6 km; S-P below the 0 km value -> 0 km.
  Origin time = P pick - iasp91 P travel time at that distance. No back-azimuth.
Usage: python scripts/localization_experiment.py   -> data/predictions/localization_events.csv, assets/fig_localization.png
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from obspy.taup import TauPyModel
from scipy.signal import hilbert

warnings.filterwarnings("ignore")
sys.path[:0] = [".", "scripts"]
import predict_das as PD
from src.das_io import load_das_event
from src.stacking import substack
from src.preprocess import bandpass, preprocess_trace
from stack_checks import after_before, fake_splits_before

DATASETS = {"Ridgecrest": ("data/stack_checks_ridgecrest.csv", "data/ridgecrest_north/data"),
            "Arcata": ("data/stack_checks_arcata.csv", "data/arcata/data")}
DEPTH_KM = 6.0
S_START, S_END, S_FRAC = 0.5, 30.0, 0.5
GRID_KM = np.arange(0.0, 600.5, 0.5)
NAVY, BLUE = "#0b2545", "#2f80ed"
FIG = "assets/fig_localization.png"
OUT = "data/predictions/localization_events.csv"


def detected_blocks(path, p_s):
    data, meta = load_das_event(path)
    fs = meta["fs"]
    blocks, counts = substack(data, fs, group=50, filtered=False)
    filt = np.array([bandpass(b, fs) for b in blocks])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = after_before(filt, fs, p_s)
        fakes = np.array([after_before(filt, fs, s) for s in fake_splits_before(p_s)])
    detected = ratio >= PD.RATIO_FACTOR * fakes.max(axis=0)
    keep = []
    for b, (x, n) in enumerate(zip(blocks, counts)):
        if n == 0 or not detected[b]:
            continue
        try:
            preprocess_trace(x, fs, p_index=round(p_s * fs))
        except ValueError:
            continue
        keep.append(b)
    return filt[keep], fs


def s_pick(filt, fs, p_pick):
    i0, i1 = int(round((p_pick + S_START) * fs)), int(round((p_pick + S_END) * fs))
    picks = []
    for x in filt:
        env = np.abs(hilbert(x))[i0:i1]
        picks.append(p_pick + S_START + np.argmax(env >= S_FRAC * env.max()) / fs)
    return float(np.median(picks)), len(picks)


def taup_tables(model):
    tp, ts = [], []
    for d in GRID_KM:
        deg = d / 111.19
        tp.append(min(a.time for a in model.get_travel_times(DEPTH_KM, deg, phase_list=["ttp"])))
        ts.append(min(a.time for a in model.get_travel_times(DEPTH_KM, deg, phase_list=["tts"])))
    return np.array(tp), np.array(ts) - np.array(tp)


def invert(sp, tp_grid, sp_grid):
    if sp < sp_grid[0]:
        return 0.0, tp_grid[0]
    above = np.nonzero(sp_grid >= sp)[0]
    if len(above) == 0:
        return np.nan, np.nan
    j = above[0]
    if j == 0:
        return GRID_KM[0], tp_grid[0]
    f = (sp - sp_grid[j - 1]) / (sp_grid[j] - sp_grid[j - 1])
    return GRID_KM[j - 1] + f * (GRID_KM[j] - GRID_KM[j - 1]), tp_grid[j - 1] + f * (tp_grid[j] - tp_grid[j - 1])


def summary(d):
    out = []
    for (ds, g), x in d.groupby(["dataset", "group"], sort=False):
        de, do = x["dist_err_km"].abs(), x["origin_err_s"].abs()
        out.append(dict(dataset=ds, group=g, n=len(x), dist_med_km=de.median(), dist_p90_km=de.quantile(0.9),
                        dist_med_rel_pct=100 * (de / x["cat_dist_km"]).median(),
                        origin_med_s=do.median(), origin_p90_s=do.quantile(0.9),
                        dist_bias_km=x["dist_err_km"].median()))
    return pd.DataFrame(out)


def figure(d):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    hi = 1.08 * max(d["cat_dist_km"].max(), d["est_dist_km"].max())
    ax.plot([0, hi], [0, hi], color="#9aa5b1", lw=1.5, ls="--", zorder=1)
    ax.text(0.97 * hi, 0.97 * hi, "1:1", ha="right", va="top", color="#5b6670", fontsize=11)
    for ds, color in (("Ridgecrest", NAVY), ("Arcata", BLUE)):
        x = d[d["dataset"] == ds]
        ax.scatter(x["cat_dist_km"], x["est_dist_km"], s=60, color=color, edgecolor="white", lw=1.5, zorder=3,
                   label=f"{ds} ({len(x)} events)")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("catalog distance (km)")
    ax.set_ylabel("estimated distance from S-P (km)")
    ax.set_title("Fiber events: distance from S-P vs catalog", loc="left", fontsize=14, color="#1b1f24")
    ax.grid(color="#e6e9ed", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, f"iasp91, depth fixed at {DEPTH_KM:.0f} km; S = envelope onset, median over detected blocks",
             fontsize=9, color="#5b6670")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG, dpi=200, facecolor="white")


if __name__ == "__main__":
    tp_grid, sp_grid = taup_tables(TauPyModel("iasp91"))
    print(f"iasp91 at {DEPTH_KM:.0f} km depth: S-P {sp_grid[0]:.2f} s at 0 km, {sp_grid[-1]:.1f} s at {GRID_KM[-1]:.0f} km; "
          f"monotonic: {bool((np.diff(sp_grid) >= 0).all())}")
    rows = []
    for ds, (checks, data_dir) in DATASETS.items():
        PD.CHECKS = checks
        for _, r in PD.test_events().iterrows():
            filt, fs = detected_blocks(os.path.join(data_dir, r["file"]), r["p_s"])
            if len(filt) == 0:
                print(ds, r["file"], "skipped, no detected block")
                continue
            p_pick = float(r["onset_s"])
            s, n = s_pick(filt, fs, p_pick)
            dist, tp = invert(s - p_pick, tp_grid, sp_grid)
            origin = p_pick - tp
            rows.append(dict(dataset=ds, event_id=r["file"].replace(".h5", ""), mag=r["mag"], n_blocks=n,
                             group="far" if r["dist_km"] >= PD.FAR_KM else "close", cat_dist_km=r["dist_km"],
                             p_pick_s=p_pick, s_pick_s=round(s, 2), s_minus_p_s=round(s - p_pick, 2),
                             est_dist_km=round(dist, 1), dist_err_km=round(dist - r["dist_km"], 1),
                             cat_origin_s=r["origin_s"], est_origin_s=round(origin, 2),
                             origin_err_s=round(origin - r["origin_s"], 2)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200):
        print(d.drop(columns=["p_pick_s", "s_pick_s", "cat_origin_s", "est_origin_s"]).to_string(index=False))
        print("\nAbsolute errors (bias = median signed distance error, + = too far)")
        print(summary(d).round(1).to_string(index=False))
    figure(d)
    print(f"\nsaved {OUT} and {FIG}")
