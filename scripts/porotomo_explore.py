"""EXPLORATORY, not part of the frozen results: is DAG-2 (SPE Phase II, 2018-12-19, 394 km) anywhere in the PoroTomo DAS
record? Whole-array stack SNR at P and Lg in fixed bands, a spectrogram, an f-k velocity filter (keeps > 3 km/s along the
fiber), and the nearest public seismometer (NN.PAH, 34 km) as a check. No classifier.
Channel layout: the 2018 files give only the 2016 cable's bounding box, so channels are taken in fiber order (no coordinates).
Usage: python scripts/porotomo_explore.py   (needs the 6 files from data/porotomo; downloads NN.PAH once)
"""
import glob
import os
from datetime import datetime, timedelta

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel
from scipy.signal import butter, resample_poly, sosfiltfilt, spectrogram
from scipy.signal.windows import tukey

DATA = "data/porotomo"
FIG = "assets/fig_porotomo_dag2_exploratory.png"
ORIGIN = datetime(2018, 12, 19, 18, 45, 57, 208000)  # USGS nn00670843
SRC = (37.1124, -116.0632, 0.2998)  # lat, lon, depth km (SPE DAG-2 at 299.8 m)
ARRAY = (39.80569, -119.00375)  # centre of the cable bounding box
FS_RAW, DEC = 1000, 20
FS = FS_RAW / DEC  # 50 Hz is plenty for bands up to 8 Hz
BANDS = [(0.5, 2.0), (1.0, 4.0), (2.0, 8.0)]
V_MIN = 3000.0  # f-k keeps apparent velocity above this along the fiber
DX = 1.021
NAVY, BLUE, LIGHT, SLATE = "#0b2545", "#2f80ed", "#7db7f5", "#8da2b8"
TAUP = TauPyModel("iasp91")


def arrivals(lat, lon):
    d_km = gps2dist_azimuth(SRC[0], SRC[1], lat, lon)[0] / 1000
    tp = min(a.time for a in TAUP.get_travel_times(SRC[2], kilometers2degrees(d_km), phase_list=["ttp"]))
    return d_km, tp, (d_km / 3.6, d_km / 3.2)  # Lg group velocity 3.6-3.2 km/s


def load_das():
    files = sorted(glob.glob(f"{DATA}/SILIXA_*.h5"))
    pad = 2 * DEC * 50  # 2 s of raw samples borrowed from the neighbours, so file joins don't ring
    out, t0 = [], None
    for i, p in enumerate(files):
        with h5py.File(p, "r") as f:
            x = f["DasRawData/RawData"][:]
            if t0 is None:
                s = f["DasRawData/DasTimeArray"].attrs["StartTime"]
                t0 = datetime.strptime((s.decode() if isinstance(s, bytes) else str(s)).rstrip("Z")[:26], "%Y-%m-%dT%H:%M:%S.%f")
        before = after = np.zeros((0, x.shape[1]), x.dtype)
        if i > 0:
            with h5py.File(files[i - 1], "r") as f:
                before = f["DasRawData/RawData"][-pad:]
        if i < len(files) - 1:
            with h5py.File(files[i + 1], "r") as f:
                after = f["DasRawData/RawData"][:pad]
        xx = np.concatenate([before, x, after])
        y = np.concatenate([resample_poly(xx[:, c:c + 784].astype(np.float64), 1, DEC, axis=0)
                            for c in range(0, xx.shape[1], 784)], axis=1)
        out.append(y[len(before) // DEC: len(y) - len(after) // DEC])
    d = np.concatenate(out).T  # (channels, time)
    d -= d.mean(axis=1, keepdims=True)
    d /= d.std(axis=1, keepdims=True)  # same channel weighting as substack()
    return d, t0


def fk_filter(d):
    nc, nt = d.shape
    x = d * tukey(nc, 0.05)[:, None] * tukey(nt, 0.02)[None, :]
    F = np.fft.fft(np.fft.rfft(x, axis=1), axis=0)
    k = np.abs(np.fft.fftfreq(nc, DX))[:, None]
    f = np.fft.rfftfreq(nt, 1 / FS)[None, :]
    v = np.divide(f, k, out=np.full((nc, f.size), np.inf), where=k > 0)
    w = np.clip((v - 0.8 * V_MIN) / (0.2 * V_MIN), 0, 1)  # linear ramp from 2.4 to 3 km/s, k = 0 always kept
    return np.fft.irfft(np.fft.ifft(F * w, axis=0), n=nt, axis=1)


def bp(x, lo, hi, fs, axis=-1):
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos"), x, axis=axis)


def snr(series, t, win, noise_end, energy=False):
    # signal window value vs the same-length windows sliding over the pre-P noise
    L = win[1] - win[0]
    val = lambda a: (np.sqrt(series[(t >= a) & (t < a + L)].mean()) if energy
                     else np.sqrt((series[(t >= a) & (t < a + L)] ** 2).mean()))
    noise = np.array([val(a) for a in np.arange(5.0, noise_end - L, 0.5)])
    med = np.median(noise)
    return val(win[0]) / med, np.percentile(noise, 95) / med


def table(rows):
    print(f"{'measure':>34} {'band':>9} {'SNR at P':>9} {'SNR at Lg':>10} {'noise 95th (P / Lg win)':>25}")
    for r in rows:
        print(f"{r[0]:>34} {r[1]:>9} {r[2]:9.2f} {r[3]:10.2f} {r[4]:12.2f} / {r[5]:.2f}")


def station():
    from obspy import read, read_inventory
    from obspy.clients.fdsn import Client
    ms, xml = f"{DATA}/NN_PAH_HHZ_dag2.mseed", f"{DATA}/NN_PAH_HHZ.xml"
    t0, t1 = UTCDateTime(2018, 12, 19, 18, 45, 51, 804325), UTCDateTime(2018, 12, 19, 18, 48, 51, 804325)
    if not os.path.exists(ms):  # only hit the FDSN server the first time
        cl = Client("EARTHSCOPE", timeout=60)
        cl.get_waveforms("NN", "PAH", "*", "HHZ", t0 - 60, t1 + 60).write(ms, format="MSEED")
        cl.get_stations(network="NN", station="PAH", channel="HHZ", starttime=t0, endtime=t1, level="response").write(xml, format="STATIONXML")
    tr = read(ms).merge(fill_value=0)[0]
    tr.detrend("demean")
    tr.remove_response(inventory=read_inventory(xml), output="VEL", pre_filt=(0.2, 0.4, 40, 45))
    inv = read_inventory(xml)
    sta = inv[0][0]
    tr.trim(t0, t1)
    return tr, (sta.latitude, sta.longitude)


if __name__ == "__main__":
    d_km, tp, (lg0, lg1) = arrivals(*ARRAY)
    d, t0 = load_das()
    t = np.arange(d.shape[1]) / FS
    o = (ORIGIN - t0).total_seconds()
    P = o + tp
    win_p, win_lg = (P - 1, P + 5), (o + lg0, o + lg1)
    print(f"DAS: {d.shape[0]} channels x {d.shape[1]} samples at {FS:.0f} Hz from {t0.time()} UTC; {d_km:.1f} km; "
          f"P at {P:.2f} s, Lg window {win_lg[0]:.1f}-{win_lg[1]:.1f} s into the record")

    rows, curves = [], {}
    stack = d.mean(axis=0)
    dfk = fk_filter(d)
    stack_fk = dfk.mean(axis=0)
    print(f"f-k: removes {1 - (dfk[:, t < P - 2] ** 2).mean() / (d[:, t < P - 2] ** 2).mean():.0%} of pre-P energy per channel; "
          f"stack before/after f-k correlation {np.corrcoef(stack, stack_fk)[0, 1]:.3f} (a plain stack is already the k=0 part)")
    for lo, hi in BANDS:
        b = f"{lo}-{hi} Hz"
        s = bp(stack, lo, hi, FS)
        curves[b] = s
        rows.append(("DAS array stack (coherent)", b, *[snr(s, t, w, P - 2)[0] for w in (win_p, win_lg)],
                     *[snr(s, t, w, P - 2)[1] for w in (win_p, win_lg)]))
        for name, x in (("DAS energy stack (incoherent)", d), ("DAS f-k > 3 km/s, energy stack", dfk)):
            e = (bp(x, lo, hi, FS, axis=1) ** 2).mean(axis=0)
            rows.append((name, b, *[snr(e, t, w, P - 2, energy=True)[0] for w in (win_p, win_lg)],
                         *[snr(e, t, w, P - 2, energy=True)[1] for w in (win_p, win_lg)]))

    tr, (slat, slon) = station()
    s_km, s_tp, (s_lg0, s_lg1) = arrivals(slat, slon)
    ts = tr.times()  # seconds from the same start time as the DAS record
    sp, slg = (o + s_tp - 1, o + s_tp + 5), (o + s_lg0, o + s_lg1)
    print(f"NN.PAH: {s_km:.1f} km from DAG-2, {tr.stats.sampling_rate:.0f} Hz, P at {o + s_tp:.2f} s, "
          f"Lg window {slg[0]:.1f}-{slg[1]:.1f} s")
    st_curves = {}
    for lo, hi in BANDS:
        b = f"{lo}-{hi} Hz"
        y = bp(tr.data.astype(float), lo, hi, tr.stats.sampling_rate)
        st_curves[b] = y
        rows.append(("NN.PAH seismometer (HHZ)", b, *[snr(y, ts, w, o + s_tp - 2)[0] for w in (sp, slg)],
                     *[snr(y, ts, w, o + s_tp - 2)[1] for w in (sp, slg)]))
    print()
    table(rows)

    fig = plt.figure(figsize=(16, 10), dpi=120)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.6, 1], hspace=0.45, wspace=0.18, left=0.06, right=0.98, top=0.9, bottom=0.07)
    rel = lambda x: x - o
    for i, (y, tt, color, label, pw, lw) in enumerate([
            (curves["1.0-4.0 Hz"], t, BLUE, "DAS whole-array stack, 1-4 Hz", win_p, win_lg),
            (st_curves["1.0-4.0 Hz"], ts, NAVY, f"NN.PAH seismometer ({s_km:.0f} km), 1-4 Hz", sp, slg)]):
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(rel(tt), y / np.abs(y[(tt > 5) & (tt < tt[-1] - 5)]).max(), color=color, lw=0.7)
        for w, name in ((pw, "P"), (lw, "Lg")):
            ax.axvspan(rel(w[0]), rel(w[1]), color=LIGHT, alpha=0.35, lw=0)
            ax.text(rel(w[0]) + 0.5, 0.92, name, color=NAVY, fontsize=11, weight="bold", va="top")
        ax.set_xlim(rel(5), rel(t[-1] - 5)); ax.set_ylim(-1.1, 1.1); ax.set_yticks([])
        ax.set_title(label, loc="left", fontsize=12, color=NAVY)
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
    ax = fig.add_subplot(gs[2, 0])
    f_, tt_, Sxx = spectrogram(stack, fs=FS, nperseg=256, noverlap=224)
    keep = f_ <= 10
    ax.pcolormesh(rel(tt_), f_[keep], 10 * np.log10(Sxx[keep] + 1e-20), cmap="Blues", shading="auto")
    for w in (win_p, win_lg):
        ax.axvline(rel(w[0]), color=NAVY, lw=1.2, ls="--"); ax.axvline(rel(w[1]), color=NAVY, lw=1.2, ls="--")
    ax.set_xlim(rel(5), rel(t[-1] - 5)); ax.set_ylabel("Hz"); ax.set_xlabel("seconds after DAG-2 origin (18:45:57.2 UTC)")
    ax.set_title("Spectrogram of the DAS whole-array stack (dB)", loc="left", fontsize=12, color=NAVY)

    measures = ["DAS array stack (coherent)", "DAS energy stack (incoherent)", "DAS f-k > 3 km/s, energy stack", "NN.PAH seismometer (HHZ)"]
    colors = [BLUE, LIGHT, SLATE, NAVY]
    for j, (col, title) in enumerate(((2, "SNR at P"), (3, "SNR at Lg"))):
        ax = fig.add_subplot(gs[j, 1])
        for m_i, (m, c) in enumerate(zip(measures, colors)):
            vals = [r for r in rows if r[0] == m]
            xs = np.arange(len(BANDS)) + (m_i - 1.5) * 0.2
            ax.bar(xs, [r[col] for r in vals], width=0.18, color=c, label=m)
            ax.scatter(xs, [r[col + 2] for r in vals], marker="_", s=180, color=NAVY, zorder=3,
                       label="noise 95th percentile" if m_i == 0 else None)
        ax.axhline(1, color=SLATE, lw=0.8)
        ax.set_xticks(range(len(BANDS))); ax.set_xticklabels([f"{lo}-{hi} Hz" for lo, hi in BANDS])
        ax.set_title(title, loc="left", fontsize=12, color=NAVY)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        if j == 0:
            handles, labels = ax.get_legend_handles_labels()
    leg = fig.add_subplot(gs[2, 1])
    leg.axis("off")
    leg.legend(handles, labels, fontsize=11, frameon=False, loc="center left")
    fig.suptitle("EXPLORATORY: DAG-2 (underground chemical, ML 2.3) on the PoroTomo DAS array, 394 km",
                 x=0.06, ha="left", fontsize=16, weight="bold", color=NAVY)
    fig.savefig(FIG)
    print("\nsaved", FIG)
