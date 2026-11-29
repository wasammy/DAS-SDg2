"""~20 s demo for the final talk: Ridgecrest DAS waterfall -> 50-channel stack -> live output of the
strain-rate-trained v2 ensemble. Run from the repo root.
Usage: python scripts/make_demo_animation.py            -> assets/demo_ridgecrest.mp4 (needs imageio-ffmpeg or ffmpeg)
       python scripts/make_demo_animation.py --preview  -> three PNG frames in the temp folder
"""
import os
import shutil
import sys
import tempfile
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from matplotlib.patches import Rectangle
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
sys.path[:0] = [".", "scripts"]
import predict_das as PD
from src.das_io import load_das_event
from src.stacking import substack

EVENT = "ci39493944"  # M5.8, 93 km, cleanest far event the model got right
SR_MODELS = "data/models/rf_lt5_srtrained_ensemble.joblib"
OUT = "assets/demo_ridgecrest.mp4"
FPS, N1, N2, N3 = 20, 160, 140, 100          # 8 s waterfall, 7 s stack, 5 s result
T0, T1 = 30.0, 110.0                         # seconds of the file shown
INK, INK2, MUTED, GRID = "#191919", "#666666", "#b0b0b0", "#e7e7e7"
BLUE, ACCENT = "#257de0", "#f47230"

plt.rcParams.update({"font.size": 22, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "figure.facecolor": "white"})


def prepare():
    checks = pd.read_csv("data/stack_checks_ridgecrest.csv").set_index("file").loc[f"{EVENT}.h5"]
    path = os.path.join(PD.DATA_DIR, f"{EVENT}.h5")
    p_s = float(checks["p_s"])

    feats = PD.block_features(path, p_s)
    models = joblib.load(SR_MODELS)
    p_une = float(np.mean([np.median(m.predict_proba(feats[PD.FEATURES_11])[:, 1]) for m in models]))

    data, meta = load_das_event(path)
    fs = meta["fs"]
    sos = butter(4, [0.5, 10.0], btype="bandpass", fs=fs, output="sos")
    filt = sosfiltfilt(sos, data - data.mean(axis=1, keepdims=True), axis=1)[:, ::5]
    fs_w = fs / 5
    t = np.arange(filt.shape[1]) / fs_w
    pre = filt[:, int(T0 * fs_w):int((p_s - 2) * fs_w)].std(axis=1, keepdims=True)
    pre[pre == 0] = 1.0
    wf = filt / pre
    keep = (t >= T0) & (t <= T1)
    wf, tw = wf[:, keep], t[keep]

    # show the block with the clearest arrival
    best = feats.sort_values("ratio", ascending=False).iloc[0]
    b = int(best["block"])
    blocks, _ = substack(data, fs, group=50, filtered=False)
    y = sosfiltfilt(sos, blocks[b])
    ts = np.arange(len(y)) / fs
    ks = (ts >= T0) & (ts <= T1)
    y, ts = y[ks], ts[ks]
    y = y / np.abs(y).max()
    return dict(p_s=p_s, p_une=p_une, n_blocks=len(feats), n_models=len(models), wf=wf, tw=tw, n_ch=data.shape[0],
                block=b, y=y, ts=ts, mag=float(meta["magnitude"]), dist_km=float(checks["dist_km"]))


def build(d):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.0, 1], height_ratios=[1.6, 1], left=0.07, right=0.98,
                          top=0.83, bottom=0.09, wspace=0.12, hspace=0.38)
    ax_w, ax_s, ax_r = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    fig.text(0.07, 0.94, "Can a classifier trained on seismometers read fiber-optic data?", fontsize=34, weight="bold")
    fig.text(0.07, 0.895, f"Ridgecrest DAS cable  ·  catalog earthquake M{d['mag']:.1f}, {d['dist_km']:.0f} km away",
             fontsize=22, color=INK2)

    v = np.percentile(np.abs(d["wf"]), 98)
    ax_w.imshow(d["wf"], aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest",
                extent=(d["tw"][0], d["tw"][-1], d["n_ch"], 0))
    cover = Rectangle((T0, 0), T1 - T0, d["n_ch"], color="white", zorder=3)
    ax_w.add_patch(cover)
    ax_w.set_ylabel("channel (8 m apart)")
    t1 = ax_w.set_title(f"1. Fiber recording, 0.5-10 Hz: strain rate on all {d['n_ch']:,} channels", loc="left",
                        fontsize=24, color=INK)
    ax_w.set_xlim(T0, T1)
    ax_w.tick_params(labelbottom=False)
    lo, hi = d["block"] * 50, d["block"] * 50 + 50
    band = ax_w.add_patch(Rectangle((T0 + 0.2, lo), T1 - T0 - 0.4, hi - lo - 4, facecolor="none", edgecolor=ACCENT,
                                    lw=5, zorder=4, alpha=0))

    ax_s.set_xlim(T0, T1)
    ax_s.set_ylim(-1.15, 1.15)
    ax_s.set_yticks([])
    ax_s.set_xlabel("time (s)")
    t2 = ax_s.set_title("2. Average of 50 neighboring channels (orange box above)", loc="left", fontsize=24,
                        color=MUTED)
    ax_s.grid(axis="x", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax_s.spines[s].set_visible(False)
    line, = ax_s.plot([], [], color=BLUE, lw=1.6)
    p_line = ax_s.axvline(d["p_s"], color=INK, lw=2.5, alpha=0)
    p_txt = ax_s.text(d["p_s"] + 0.8, 0.95, "P arrival", fontsize=22, weight="bold", va="top", alpha=0)

    ax_r.axis("off")
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    t3 = ax_r.text(0.02, 0.97, "3. Classifier output", fontsize=24, va="top", color=MUTED)
    res = [ax_r.text(0.02, 0.80, "EARTHQUAKE" if d["p_une"] <= 0.5 else "EXPLOSION", fontsize=44, weight="bold",
                     va="top", alpha=0),
           ax_r.text(0.02, 0.67, f"P(UNE) = {d['p_une']:.2f}", fontsize=36, va="top", alpha=0),
           ax_r.text(0.02, 0.595, "probability of an underground\nnuclear explosion", fontsize=18, color=INK2,
                     va="top", alpha=0)]
    bar_bg = Rectangle((0.02, 0.43), 0.9, 0.06, facecolor="#efefef", edgecolor="none", alpha=0)
    bar = Rectangle((0.02, 0.43), 0.9 * d["p_une"], 0.06, facecolor=BLUE, edgecolor="none", alpha=0)
    for r in (bar_bg, bar):
        ax_r.add_patch(r)
    thr = ax_r.plot([0.02 + 0.45] * 2, [0.40, 0.52], color=INK, lw=2, ls="--", alpha=0)[0]
    res += [ax_r.text(0.02, 0.37, "0", fontsize=17, color=INK2, va="top", alpha=0),
            ax_r.text(0.47, 0.37, "0.5", fontsize=17, color=INK2, va="top", ha="center", alpha=0),
            ax_r.text(0.92, 0.37, "1", fontsize=17, color=INK2, va="top", ha="right", alpha=0),
            ax_r.text(0.02, 0.26, f"Catalog: earthquake  →  {'correct' if d['p_une'] <= 0.5 else 'wrong'}",
                      fontsize=22, va="top", alpha=0),
            ax_r.text(0.02, 0.15, f"Mean of {d['n_models']} random forests trained\nonly on seismometer data "
                                  f"(as strain rate),\nmedian over {d['n_blocks']} stacked blocks", fontsize=17,
                      color=INK2, va="top", alpha=0)]
    titles = [t1, t2, t3]

    def update(i):
        step = 0 if i < N1 else (1 if i < N1 + N2 else 2)
        for k, tt in enumerate(titles):
            tt.set_color(INK if k == step else MUTED)
        if i < N1:
            x = T0 + (T1 - T0) * (i + 1) / N1
            cover.set_x(x)
            cover.set_width(T1 - x)
        else:
            cover.set_width(0)
        if i >= N1:
            j = i - N1
            band.set_alpha(min(1.0, j / 15))
            k = int(len(d["y"]) * min(1.0, (j + 1) / N2))
            line.set_data(d["ts"][:k], d["y"][:k])
            if k and d["ts"][k - 1] >= d["p_s"]:
                a = min(1.0, (d["ts"][k - 1] - d["p_s"]) / 2.0 + 0.3)
                p_line.set_alpha(a)
                p_txt.set_alpha(a)
        if i >= N1 + N2:
            a = min(1.0, (i - N1 - N2) / 20)
            for r in res + [bar_bg, bar, thr]:
                r.set_alpha(a)
        return []

    return fig, update


if __name__ == "__main__":
    d = prepare()
    print(f"{EVENT}: P(UNE) {d['p_une']:.3f} from {d['n_models']} models, {d['n_blocks']} blocks; "
          f"stack shown = block {d['block']}")
    fig, update = build(d)
    n = N1 + N2 + N3
    if "--preview" in sys.argv:
        here = tempfile.gettempdir()
        for i in range(n):
            update(i)
            if i in (N1 // 2, N1 + N2 - 1, n - 1):
                fig.savefig(os.path.join(here, f"demo_frame_{i:03d}.png"))
        print("saved preview frames to", here)
        sys.exit()
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        if not shutil.which("ffmpeg"):
            sys.exit("no ffmpeg found: run  python -m pip install imageio-ffmpeg  (or install ffmpeg), then rerun")
    anim = animation.FuncAnimation(fig, update, frames=n, interval=1000 / FPS, blit=False)
    anim.save(OUT, writer=animation.FFMpegWriter(fps=FPS, bitrate=8000, extra_args=["-pix_fmt", "yuv420p"]), dpi=100)
    print(f"saved {OUT}: {n} frames, {n / FPS:.0f} s, 1920x1080")
