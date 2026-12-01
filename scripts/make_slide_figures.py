"""Final-talk figures (1920x1080, blue scheme): fig_eq_vs_une, fig_seis_vs_das, fig_confusion_seis, fig_fiber_results,
fig_feature_importance (from the saved strain-rate v2 ensemble, no retraining), fig_avg_envelope_spectrum and
fig_eq_vs_une_typical (set C traces).
Run from the repo root. Needs the saved prediction CSVs in data/predictions (setc_cv_predictions.csv comes from the
set C 5-fold run); the CI.SRT trace is downloaded from SCEDC once and cached in data/ridgecrest_north/seis.
Usage: python scripts/make_slide_figures.py
"""
import os
import sys
import warnings

import h5py
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")
sys.path[:0] = [".", "scripts"]
import predict_das as PD
from evaluate import wilson
from src.das_convert import velocity_to_strain_rate
from src.das_io import load_das_event
from src.preprocess import preprocess_trace
from src.stacking import substack
from src.training_set import load_gtune

NAVY, BLUE, LIGHT = "#0b2545", "#2f80ed", "#7db7f5"
INK2, GRID = "#4a5560", "#e3e8ee"
plt.rcParams.update({"font.size": 26, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#b8c2cc", "figure.facecolor": "white", "axes.facecolor": "white",
                     "text.color": NAVY})
SEIS_DIR = "data/ridgecrest_north/seis"
EVENT = "ci39493944"
T = np.arange(1200) / 20.0


def new_fig(rows):
    fig, axes = plt.subplots(rows, 1, figsize=(19.2, 10.8), dpi=100, sharex=True)
    return fig, np.atleast_1d(axes)


def trace_panel(ax, y, color, label):
    ax.plot(T, y, color=color, lw=1.6)
    ax.axvline(10, color=NAVY, lw=2.5, ls="--")
    ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([-1, 0, 1])
    ax.set_xlim(0, 60)
    ax.grid(axis="x", color=GRID, lw=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.995, 0.97, label, transform=ax.transAxes, ha="right", va="top", fontsize=26, weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=4))


def p_label(ax):
    ax.text(10.4, 1.08, "P", fontsize=26, weight="bold", va="top", color=NAVY)


def eq_vs_une():
    # cleanest same-station, same-year pair in the matched set
    une_id, eq_id, net, sta = "198806021300", "EQ19881011133006", "BK", "MHC"
    g = load_gtune()
    u = g[(g["evid"].astype(str) == une_id) & (g["net"] == net) & (g["station"] == sta)].iloc[0]
    m = pd.read_hdf("data/gtune/eqs_matched.h5", "df")
    e = m[(m["evid"].astype(str) == eq_id) & (m["net"] == net) & (m["station"] == sta)].iloc[0]
    wins = []
    for r in (u, e):
        fs = float(r["sampling_rate"])
        wins.append(preprocess_trace(r["waveform"], fs, p_index=round(10.0 * fs))[0])
    fig, (a1, a2) = new_fig(2)
    trace_panel(a1, wins[0], NAVY, f"Explosion (UNE), 2 Jun 1988  ·  {net}.{sta}  ·  {u['station_dist']:.2f}°")
    trace_panel(a2, wins[1], BLUE, f"Earthquake M{e['mag']:.1f}, 11 Oct 1988  ·  {net}.{sta}  ·  "
                                   f"{e['station_dist']:.2f}°")
    p_label(a1)
    p_label(a2)
    a2.set_xlabel("time (s), P at 10 s")
    fig.supylabel("normalized amplitude", fontsize=24, color=INK2, x=0.012)
    fig.suptitle("Same station, same year: explosion vs earthquake", x=0.06, ha="left", fontsize=36, weight="bold",
                 y=0.975)
    fig.text(0.06, 0.885, "Seismometer velocity after our preprocessing: 0.5-10 Hz, 20 Hz, 60 s window, peak = 1",
             fontsize=22, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.85, bottom=0.1, hspace=0.18)
    fig.savefig("assets/fig_eq_vs_une.png")


def eq_vs_une_typical():
    # pick a same-station pair where each trace sits near its own class median on both features
    import build_features as B
    import cv_predictions as CV
    feats = ["energy_centroid_time", "spectral_centroid"]
    C = CV.set_c().reset_index(drop=True)
    med = C.groupby("label")[feats].median()
    iqr = C.groupby("label")[feats].quantile(0.75) - C.groupby("label")[feats].quantile(0.25)
    C["typ"] = [max(abs(r[f] - med.loc[r["label"], f]) / iqr.loc[r["label"], f] for f in feats) for _, r in C.iterrows()]
    raw = {"UNE": load_gtune(), "EQ": pd.read_hdf("data/gtune/eqs_matched.h5", "df")}
    look = {}
    for lab, df in raw.items():
        for _, r in df.iterrows():
            look[(lab, str(r["evid"]), r["net"], r["station"])] = r

    def snr(r):  # same SNR test as build_features: ratio at P over the best fake window
        fs = float(r["sampling_rate"])
        y = B.bandpass(np.asarray(r["waveform"], dtype=float)[: int(60 * fs)], fs)
        return B.after_before(y, fs, B.P_OFFSET_S) / np.nanmax([B.after_before(y, fs, s) for s in B.FAKE_SPLITS_S])

    U, E = C[C["label"] == "UNE"], C[C["label"] == "EQ"]
    pairs = U.merge(E, on=["net", "station"], suffixes=("_u", "_e"))
    pairs = pairs[(pairs["dist_deg_u"] - pairs["dist_deg_e"]).abs() <= 0.5].copy()
    pairs["score"] = pairs[["typ_u", "typ_e"]].max(axis=1)
    pairs = pairs.sort_values("score")
    chosen = None
    for _, p in pairs.iterrows():
        ru = look[("UNE", str(p["event_id_u"]), p["net"], p["station"])]
        re_ = look[("EQ", str(p["event_id_e"]), p["net"], p["station"])]
        su, se = snr(ru), snr(re_)
        if su >= 3 and se >= 3:
            chosen = (p, ru, re_, su, se)
            break
    p, u, e, su, se = chosen
    print(f"eq_vs_une_typical: {len(pairs)} same-station pairs within 0.5 deg; chosen pair score {p['score']:.2f} "
          f"(0 = exactly at both medians, 1 = one IQR away)")
    for lab, s, ev, d in (("UNE", "u", p["event_id_u"], p["dist_deg_u"]), ("EQ", "e", p["event_id_e"], p["dist_deg_e"])):
        print(f"  {lab} {ev} {p['net']}.{p['station']} {d * 111.19:.0f} km, SNR ratio {su if s == 'u' else se:.1f}: "
              + "; ".join(f"{f} {p[f + '_' + s]:.2f} (class median {med.loc[lab, f]:.2f}, IQR {iqr.loc[lab, f]:.2f})" for f in feats))

    wins = [preprocess_trace(r["waveform"], float(r["sampling_rate"]), p_index=round(10.0 * float(r["sampling_rate"])))[0]
            for r in (u, e)]
    date = lambda s: pd.Timestamp(s[:8]).strftime("%-d %b %Y") if os.name != "nt" else pd.Timestamp(s[:8]).strftime("%#d %b %Y")
    ud, ed = date(str(p["event_id_u"])), date(str(p["event_id_e"]).replace("EQ", ""))
    sta = f"{p['net']}.{p['station']}"
    fig, (a1, a2) = new_fig(2)
    trace_panel(a1, wins[0], NAVY, f"Explosion (UNE), {ud}  ·  {sta}  ·  {p['dist_deg_u'] * 111.19:.0f} km")
    trace_panel(a2, wins[1], BLUE, f"Earthquake M{e['mag']:.1f}, {ed}  ·  {sta}  ·  {p['dist_deg_e'] * 111.19:.0f} km")
    p_label(a1)
    p_label(a2)
    a2.set_xlabel("time (s), P at 10 s")
    fig.supylabel("normalized amplitude", fontsize=24, color=INK2, x=0.012)
    same_year = ud[-4:] == ed[-4:]
    fig.suptitle(f"Same station{', same year' if same_year else ''}: explosion vs earthquake", x=0.06, ha="left",
                 fontsize=36, weight="bold", y=0.975)
    fig.text(0.06, 0.885, "Typical example: each trace is near its class's median", fontsize=22, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.85, bottom=0.1, hspace=0.18)
    fig.savefig("assets/fig_eq_vs_une_typical.png")


def srt_velocity(meta):
    from obspy import UTCDateTime, read, read_inventory
    from obspy.clients.fdsn import Client
    os.makedirs(SEIS_DIR, exist_ok=True)
    ms, xml = f"{SEIS_DIR}/{EVENT}_CI_SRT_HHZ.mseed", f"{SEIS_DIR}/CI_SRT_HHZ.xml"
    t0 = UTCDateTime(str(meta["event_time"]).split("+")[0])
    if not os.path.exists(ms):  # only hit SCEDC the first time
        cl = Client("SCEDC", timeout=60)
        cl.get_waveforms("CI", "SRT", "*", "HHZ", t0 - 30, t0 + 150).write(ms, format="MSEED")
        cl.get_stations(network="CI", station="SRT", channel="HHZ", starttime=t0, endtime=t0 + 150,
                        level="response").write(xml, format="STATIONXML")
    st = read(ms).merge(fill_value=0)
    tr = st[0]
    tr.detrend("demean")
    tr.remove_response(inventory=read_inventory(xml), output="VEL", pre_filt=(0.05, 0.1, 40, 45))
    return tr, t0


def seis_vs_das():
    from obspy.geodetics import gps2dist_azimuth
    from obspy.taup import TauPyModel
    path = os.path.join(PD.DATA_DIR, f"{EVENT}.h5")
    data, meta = load_das_event(path)
    with h5py.File(path) as f:
        a = dict(f["data"].attrs)
    tr, t0 = srt_velocity(a)
    fs = tr.stats.sampling_rate
    d_km = gps2dist_azimuth(a["latitude"], a["longitude"], 35.69235, -117.75051)[0] / 1000
    tp = TauPyModel("iasp91").get_travel_times(max(0.0, float(a["depth_km"])), d_km / 111.19, phase_list=["ttp"])[0].time
    p_idx = round((t0 + tp - tr.stats.starttime) * fs)
    v = tr.data.astype(float)
    w_vel = preprocess_trace(v, fs, p_index=p_idx)[0]
    w_sr = preprocess_trace(velocity_to_strain_rate(v, fs), fs, p_index=p_idx)[0]  # convert at the raw rate, like training

    checks = pd.read_csv(PD.CHECKS).set_index("file").loc[f"{EVENT}.h5"]
    p_s = float(checks["p_s"])
    feats = PD.block_features(path, p_s)
    b = int(feats.sort_values("ratio", ascending=False).iloc[0]["block"])  # block with the clearest arrival
    blocks, _ = substack(data, meta["fs"], group=50, filtered=False)
    w_das = preprocess_trace(blocks[b], meta["fs"], p_index=round(p_s * meta["fs"]))[0]

    fig, axes = new_fig(3)
    trace_panel(axes[0], w_vel, NAVY, f"Seismometer CI.SRT: velocity (what we had)")
    trace_panel(axes[1], w_sr, BLUE, "Seismometer (vertical), converted to strain rate")
    trace_panel(axes[2], w_das, BLUE, f"Fiber (DAS): strain rate, 50-channel stack (what we test on)")
    for ax in axes:
        p_label(ax)
    axes[2].set_xlabel("time (s), P at 10 s")
    fig.supylabel("normalized amplitude", fontsize=24, color=INK2, x=0.012)
    fig.suptitle("One earthquake, three views", x=0.06, ha="left", fontsize=36, weight="bold", y=0.975)
    fig.text(0.06, 0.885, f"M{a['magnitude']:.1f}, {checks['dist_km']:.0f} km from the Ridgecrest cable; "
                          f"CI.SRT is {gps2dist_azimuth(35.65, -117.71, 35.69235, -117.75051)[0] / 1000:.0f} km "
                          f"from the cable. Same preprocessing for all three.", fontsize=22, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.85, bottom=0.1, hspace=0.2)
    fig.savefig("assets/fig_seis_vs_das.png")
    print(f"seis_vs_das: SRT {d_km:.0f} km from the event, P {tp:.1f} s after origin, {fs:.0f} Hz; DAS block {b}")


def confusion_seis():
    d = pd.read_csv("data/predictions/setc_cv_predictions.csv")
    classes, names = ["EQ", "UNE"], ["Earthquake", "Explosion"]
    cm = pd.crosstab(d["label"], d["pred"]).reindex(index=classes, columns=classes, fill_value=0).to_numpy()
    row_pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    fold_acc = 100 * d.assign(ok=d["label"] == d["pred"]).groupby("fold")["ok"].mean()
    ok = int(np.trace(cm))

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes((0.17, 0.06, 0.42, 0.68))
    cmap = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", LIGHT, BLUE, NAVY])
    ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ink = "white" if row_pct[i, j] > 45 else NAVY
            ax.text(j, i - 0.08, f"{cm[i, j]}", ha="center", va="center", fontsize=60, weight="bold", color=ink)
            ax.text(j, i + 0.22, f"{row_pct[i, j]:.1f}%", ha="center", va="center", fontsize=30, color=ink)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Predicted\n{n.lower()}" for n in names], fontsize=26)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{n}\n({cm[i].sum()} traces)" for i, n in enumerate(names)], fontsize=26)
    ax.set_ylabel("true class", fontsize=24)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", lw=6)

    x = 0.64
    fig.text(x, 0.70, f"{100 * ok / cm.sum():.1f}%", fontsize=72, weight="bold")
    fig.text(x, 0.645, f"correct overall ({ok} of {cm.sum()} traces)", fontsize=26, color=INK2)
    fig.text(x, 0.52, f"Earthquakes:  {row_pct[0, 0]:.1f}% correct", fontsize=28)
    fig.text(x, 0.46, f"Explosions:   {row_pct[1, 1]:.1f}% correct", fontsize=28)
    fig.text(x, 0.34, f"Fold accuracy {fold_acc.mean():.1f} ± {fold_acc.std(ddof=0):.1f}%\n"
                      f"(5 folds, split by event)", fontsize=24, color=INK2, linespacing=1.5)
    fig.suptitle("Seismometers: earthquake vs explosion", x=0.06, ha="left", fontsize=36, weight="bold", y=0.975)
    fig.text(0.06, 0.885, "Under 5°, station-years with both classes only. Counts summed over 5 folds; "
                          "% of each true class.", fontsize=22, color=INK2)
    fig.savefig("assets/fig_confusion_seis.png")
    print(f"confusion_seis: {ok}/{cm.sum()} = {100 * ok / cm.sum():.1f}%, folds {fold_acc.mean():.1f} +/- "
          f"{fold_acc.std(ddof=0):.1f}")


def fiber_results():
    r = pd.read_csv("data/predictions/ridgecrest_v2_srtrained_ensemble.csv")
    c = pd.read_csv(PD.CHECKS)
    r = r.merge(c.assign(event_id=c["file"].str.replace(".h5", "", regex=False))[["event_id", "dist_km"]],
                on="event_id", how="left")
    a = pd.read_csv("data/predictions/arcata_srv2_ensemble.csv")
    ok_r, far = r["pred"] == r["true"], r["dist_km"] >= PD.FAR_KM
    groups = [(f"Ridgecrest far\n(≥{PD.FAR_KM} km)", ok_r[far], NAVY),
              (f"Ridgecrest close\n(<{PD.FAR_KM} km)", ok_r[~far], NAVY),
              ("Ridgecrest\nall", ok_r, BLUE),
              ("Arcata\nall", a["pred"] == a["true"], LIGHT)]
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    rows = []
    for i, (name, ok, color) in enumerate(groups):
        k, n = int(ok.sum()), len(ok)
        lo, hi = wilson(k, n)
        pct = 100 * k / n
        rows.append((name.replace("\n", " "), k, n, pct, 100 * lo, 100 * hi))
        ax.bar(i, pct, width=0.62, color=color, zorder=2)
        eb = ax.errorbar(i, pct, yerr=[[pct - 100 * lo], [100 * hi - pct]], color=NAVY, lw=2.5, capsize=14, capthick=2.5,
                    zorder=4)[1:]
        for part in eb[0] + eb[1]:
            part.set_path_effects([pe.Stroke(linewidth=7, foreground="white"), pe.Normal()])
        ax.text(i, 100 * hi + 3, f"{pct:.0f}%", ha="center", va="bottom", fontsize=34, weight="bold")
        ax.text(i, -4, f"{k}/{n} events", ha="center", va="top", fontsize=24, color=INK2)
    ax.axhline(50, color=NAVY, lw=3, ls=(0, (6, 4)), zorder=3)
    ax.text(3.36, 51.5, "chance", ha="left", va="bottom", fontsize=24, color=NAVY)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=26)
    ax.tick_params(axis="x", length=0, pad=48)
    ax.set_xlim(-0.55, 3.9)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("labeled earthquake correctly (%)")
    for y in (25, 75, 100):
        ax.axhline(y, color=GRID, lw=1, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("Fiber results: seismometer-trained model on DAS earthquakes", x=0.07, ha="left", fontsize=36,
                 weight="bold", y=0.975)
    fig.text(0.07, 0.885, "Strain-rate-trained v2 ensemble (50 random forests). Error bars: Wilson 95% CI.",
             fontsize=22, color=INK2)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.17)
    fig.savefig("assets/fig_fiber_results.png")
    for row in rows:
        print("fiber_results: %-24s %d/%d = %.1f%% (CI %.1f-%.1f)" % row)


READABLE = {"rms": "RMS amplitude", "peak_rms_ratio": "Peak / RMS ratio",
            "early_e": "Early energy (P to P+5 s)", "middle_e": "Middle energy (P+5 to P+20 s)",
            "late_e": "Late energy (P+20 to P+50 s)", "dominant_frequency": "Dominant frequency",
            "spectral_centroid": "Spectral centroid", "bandwidth": "Spectral bandwidth",
            "duration_20": "Time above 20% of peak", "duration_10": "Time above 10% of peak",
            "energy_centroid_time": "Energy centroid time"}


def feature_importance():
    models = joblib.load("data/models/rf_lt5_srtrained_ensemble.joblib")
    names = list(models[0].feature_names_in_)
    imp = pd.DataFrame([m.feature_importances_ for m in models], columns=names)
    s = pd.DataFrame({"mean": imp.mean(), "sd": imp.std(ddof=0)}).sort_values("mean")  # bottom-up, so biggest ends on top
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    y = np.arange(len(s))
    ax.barh(y, s["mean"], height=0.62, color=BLUE, zorder=2)
    eb = ax.errorbar(s["mean"], y, xerr=s["sd"], fmt="none", ecolor=NAVY, lw=2.5, capsize=8, capthick=2.5, zorder=4)
    for part in eb[1] + eb[2]:
        part.set_path_effects([pe.Stroke(linewidth=6, foreground="white"), pe.Normal()])
    for yi, (m, sd) in zip(y, zip(s["mean"], s["sd"])):
        ax.text(m + sd + 0.004, yi, f"{m:.3f}", va="center", fontsize=22, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([READABLE.get(n, n) for n in s.index], fontsize=24)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, (s["mean"] + s["sd"]).max() * 1.18)
    ax.set_xlabel("mean decrease in impurity (importances sum to 1)")
    ax.grid(axis="x", color=GRID, lw=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("What the model relies on: feature importance", x=0.06, ha="left", fontsize=36, weight="bold", y=0.975)
    fig.text(0.06, 0.885, f"Mean over the {len(models)} random forests of the strain-rate-trained v2 ensemble; "
                          "error bars: ±1 SD across the forests.", fontsize=22, color=INK2)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.84, bottom=0.1)
    fig.savefig("assets/fig_feature_importance.png")
    for n, r in s[::-1].iterrows():
        print(f"feature_importance: {n:>22} {r['mean']:.3f} +/- {r['sd']:.3f}")


def avg_envelope_spectrum():
    from scipy.signal import hilbert
    import cv_predictions as CV
    from src.features import extract_features
    C = CV.set_c()
    key = lambda d, col: list(zip(d[col].astype(str), d["net"], d["station"]))
    raw = {"UNE": load_gtune(), "EQ": pd.read_hdf("data/gtune/eqs_matched.h5", "df")}
    win, worst = {}, 0.0
    for lab, df in raw.items():
        rows = C[C["label"] == lab].set_index(pd.Index(key(C[C["label"] == lab], "event_id")))
        df = df[[k in rows.index for k in key(df, "evid")]]
        ws = []
        for k, (_, r) in zip(key(df, "evid"), df.iterrows()):
            fs = float(r["sampling_rate"])
            w = preprocess_trace(r["waveform"], fs, p_index=round(10.0 * fs))[0]  # same call as training
            f = extract_features(w)
            worst = max(worst, max(abs(f[n] - rows.loc[[k], n].iloc[0]) for n in PD.FEATURES_11))
            ws.append(w)
        win[lab] = np.array(ws)
    print(f"avg_envelope_spectrum: {len(win['UNE'])} UNE, {len(win['EQ'])} EQ windows; "
          f"max |feature - training table| = {worst:.2e}")

    k = 20  # 1 s moving average on the envelope
    env = {lab: np.array([np.convolve(e, np.ones(k) / k, mode="same") for e in np.abs(hilbert(w, axis=1))]) for lab, w in win.items()}
    env = {lab: e / e.max(axis=1, keepdims=True) for lab, e in env.items()}
    freq = np.fft.rfftfreq(1200, 1 / 20.0)
    band = (freq >= 0.5) & (freq <= 10.0)
    sm = 15  # 0.25 Hz running mean on the spectrum
    spec = {}
    for lab, w in win.items():
        a = np.abs(np.fft.rfft(w, axis=1))[:, band]
        a = np.array([np.convolve(x, np.ones(sm) / sm, mode="same") for x in a])
        spec[lab] = a / a.max(axis=1, keepdims=True)
    f = freq[band]

    fig, axes = plt.subplots(1, 2, figsize=(19.2, 10.8), dpi=100, gridspec_kw=dict(width_ratios=[1.35, 1]))
    style = {"UNE": (NAVY, "Explosions (UNE)"), "EQ": (BLUE, "Earthquakes (EQ)")}
    for lab in ("EQ", "UNE"):
        color, name = style[lab]
        n = len(win[lab])
        e = slice(k // 2, -k // 2)  # drop the half-second the smoothing pads at each end
        for ax, x, y in ((axes[0], T[e], env[lab][:, e]), (axes[1], f, spec[lab])):
            lo, hi = np.percentile(y, [25, 75], axis=0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
            ax.plot(x, y.mean(axis=0), color=color, lw=3.5, label=f"{name}, n = {n}")
    ax = axes[0]
    ax.axvline(10, color=INK2, lw=2, ls="--")
    ax.text(10.5, 1.02, "P", fontsize=26, weight="bold", va="top")
    ax.set_xlim(0, 60); ax.set_ylim(0, 1.05)
    ax.set_xlabel("time in the 60 s window (s)"); ax.set_ylabel("envelope (each trace scaled to peak 1)")
    ax.set_title("Average envelope", loc="left", fontsize=28, color=NAVY)
    ax.legend(frameon=False, fontsize=22, loc="upper right")
    ax = axes[1]
    ax.set_xlim(0.5, 10); ax.set_ylim(0, 1.05)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("amplitude (each trace scaled to max 1)")
    ax.set_title("Average amplitude spectrum", loc="left", fontsize=28, color=NAVY)
    for a in axes:
        a.grid(color=GRID, lw=1)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Explosions vs earthquakes on seismometers: average shape", x=0.06, ha="left", fontsize=36,
                 weight="bold", y=0.975)
    fig.text(0.06, 0.845, "Training traces under 5°, station-years with both classes, same preprocessing as training\n"
                          "(0.5-10 Hz, 20 Hz, P at 10 s, peak = 1). Lines: mean; bands: 25-75th percentile.",
             fontsize=21, color=INK2, linespacing=1.4)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.1, wspace=0.22)
    fig.savefig("assets/fig_avg_envelope_spectrum.png")
    for lab in ("UNE", "EQ"):
        e, s = env[lab], spec[lab]
        t_cent = (e * T).sum(axis=1) / e.sum(axis=1)
        f_cent = (s * f).sum(axis=1) / s.sum(axis=1)
        print(f"avg_envelope_spectrum: {lab}: envelope centroid median {np.median(t_cent):.1f} s "
              f"(IQR {np.percentile(t_cent, 25):.1f}-{np.percentile(t_cent, 75):.1f}); spectral centroid median "
              f"{np.median(f_cent):.2f} Hz (IQR {np.percentile(f_cent, 25):.2f}-{np.percentile(f_cent, 75):.2f}); "
              f"envelope peak time median {np.median(T[e.argmax(axis=1)]):.1f} s")


if __name__ == "__main__":
    eq_vs_une()
    seis_vs_das()
    confusion_seis()
    fiber_results()
    feature_importance()
    avg_envelope_spectrum()
    eq_vs_une_typical()
