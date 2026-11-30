"""Cut event windows out of the SCEDC Ridgecrest continuous DAS (hourly SEG-Y on S3) with byte-range requests and
write them in the same layout as the Ridgecrest event files: das_info channels, 120 s at 100 Hz, catalog info as
attributes (default window origin-30 s to origin+90 s, like the event files).

Conversion (adopted): central-difference time derivative at 250 Hz (np.gradient), then plain sample-dropping to 100 Hz
(no anti-alias filter). The SEG-Y holds the time integral of the event-file quantity: on ci39493944 its derivative,
1-10 Hz, matches the event file at r = 0.999 / 0.996 (zero lag, das_info channel order).
Validation on ci39493944 against its event file (unchanged stack_checks + predict_das.block_features):
    method                          ratio at P   best fake   onset   blocks   strict rule
    event file                        76.31        1.07      46.0 s   23      pass
    gradient + anti-alias resample   135.75        1.17      45.9 s   23 same pass
    gradient + sample-dropping        93.30        1.12      46.0 s   23 same pass   <- adopted (gap x1.22)
    first difference + dropping       55.25        1.09      46.0 s   23 same pass
None hit the +-10% ratio target; all give the same strict-rule outcome, blocks, onset and features (medians within
~1%). With the adopted method, ratios at P run ~1.22x the event-file processing, so detection is somewhat more lenient
than for the 41 event-file earthquakes; divide a ratio by 1.22 to compare.

Far-earthquake run (--far): every catalog earthquake M>=3 at 90-555 km in the recording (data/catalogs/catalog_scan.csv)
that isn't among the 41 test events. Fixed rules: window = iasp91 P - 45 s to P + 75 s (P computed exactly as
stack_checks does, so it sits where it did for the 41's far events); unchanged stack_checks strict rule, reported raw
and with the ratio at P divided by the 1.22 gap; only events passing both are scored, once, with the frozen
strain-rate v2 ensemble (mean over 50 models of the median over detected blocks, EQ if P(UNE) <= 0.5).
Usage: python scripts/ridgecrest_continuous.py EVENT_ID [EVENT_ID ...] --out data/ridgecrest_continuous/blasts
       python scripts/ridgecrest_continuous.py --far   -> data/ridgecrest_continuous/far/,
                                                          data/predictions/ridgecrest_continuous_far_srv2.csv
       (event ids from data/catalogs/catalog_scan.csv; ci39493944 is looked up in its event file for validation)
"""
import argparse
import contextlib
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.signal import resample_poly

sys.path[:0] = [".", "scripts"]

BASE = "https://scedc-pds.s3.amazonaws.com/Ridgecrest_DAS/SEG-Y/hourly/"
FS_RAW, FS = 250, 100
NS = 900_000  # samples per channel per hour
TRACE = 240 + NS * 4
PRE, POST, PAD = 30.0, 90.0, 2.0  # PAD s on each side keeps edge effects out of the window
DECIMATE = "drop"  # "drop" = plain sample-dropping (adopted), "filter" = resample_poly with anti-alias filter
DERIV = "gradient"  # "gradient" = central difference (adopted), "diff" = first difference
GAP = 93.30 / 76.31  # validation gap in ratio at P, adopted method vs event file
FAR_DIR = "data/ridgecrest_continuous/far"
FAR_OUT = "data/predictions/ridgecrest_continuous_far_srv2.csv"
SR_MODELS = "data/models/rf_lt5_srtrained_ensemble.joblib"
INFO = pd.read_csv("data/ridgecrest_north/meta/das_info.csv")
SESSION = requests.Session()


def get(url, a, n):
    for _ in range(4):
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == n:
                return r.content
        except requests.RequestException:
            pass
    raise RuntimeError(f"range fetch failed: {url} {a}+{n}")


def fetch(t0, t1):
    # (1150, samples) at 250 Hz for [t0, t1), split across hour files if needed
    pieces = []
    t = t0
    while t < t1:
        hour = t.floor("h")
        end = min(t1, hour + pd.Timedelta(hours=1))
        i0 = int(round((t - hour).total_seconds() * FS_RAW))
        n = int(round((end - t).total_seconds() * FS_RAW))
        url = BASE + hour.strftime("%Y%m%d%H") + ".segy"
        offs = [3600 + int(k) * TRACE + 240 + i0 * 4 for k in INFO["index"]]
        with ThreadPoolExecutor(16) as ex:
            raw = list(ex.map(lambda o: get(url, o, n * 4), offs))
        pieces.append(np.stack([np.frombuffer(b, dtype="<f4") for b in raw]).astype(np.float64))
        t = end
    return np.concatenate(pieces, axis=1)


def convert(begin):
    # 120 s from begin, at 100 Hz
    x = fetch(begin - pd.Timedelta(seconds=PAD), begin + pd.Timedelta(seconds=PRE + POST + PAD))
    # back to the event-file quantity (scale differs per channel; substack normalizes)
    x = (np.diff(x, axis=1, prepend=x[:, :1]) if DERIV == "diff" else np.gradient(x, axis=1)) * FS_RAW
    if DECIMATE == "drop":
        y = x[:, (np.arange(int(x.shape[1] * FS / FS_RAW)) * FS_RAW) // FS]  # keep the sample at/just before each 100 Hz tick
    else:
        y = resample_poly(x - x.mean(axis=1, keepdims=True), 2, 5, axis=1)
    y = y - y.mean(axis=1, keepdims=True)
    k = int(PAD * FS)
    return y[:, k:k + int((PRE + POST) * FS)].astype(np.float32)


def write(path, data, ev, origin, begin):
    idx = int(round((origin - begin).total_seconds() * FS))
    tz = "" if idx >= 0 else "+00:00"  # idx < 0: stack_checks uses event_time - begin_time, so both need a time zone
    with h5py.File(path, "w") as f:
        d = f.create_dataset("data", data=data)
        attrs = dict(event_id=str(ev["id"]), event_time=origin.strftime("%Y-%m-%d %H:%M:%S.%f") + tz,
                     begin_time=begin.strftime("%Y-%m-%d %H:%M:%S.%f+00:00"),
                     end_time=(begin + pd.Timedelta(seconds=PRE + POST)).strftime("%Y-%m-%d %H:%M:%S.%f+00:00"),
                     event_time_index=idx if idx >= 0 else -1, dt_s=1.0 / FS, dx_m=8,
                     unit="strain rate (continuous SEG-Y, d/dt)",
                     latitude=float(ev["lat"]), longitude=float(ev["lon"]), depth_km=float(ev["depth"]),
                     magnitude=float(ev["mag"]), magnitude_type=str(ev["magtype"]), event_type=str(ev["type"]),
                     source="SCEDC continuous DAS")
        for a, v in attrs.items():
            d.attrs[a] = v


def event_row(eid):
    c = pd.read_csv("data/catalogs/catalog_scan.csv", parse_dates=["time"])
    hit = c[c["id"].astype(str) == eid]
    if len(hit):
        return hit.iloc[0]
    with h5py.File(f"data/ridgecrest_north/data/{eid}.h5", "r") as f:  # validation event, from its event file
        a = dict(f["data"].attrs)
    return pd.Series(dict(id=eid, time=pd.Timestamp(str(a["event_time"])), lat=a["latitude"], lon=a["longitude"],
                          depth=a["depth_km"], mag=a["magnitude"], magtype=a["magnitude_type"], type="earthquake"))


def taup_p(ev):
    # same as stack_checks.p_from_metadata: iasp91 'ttp' to CABLE_LATLON, depth clamped at 0
    from obspy.geodetics import locations2degrees
    from obspy.taup import TauPyModel
    import stack_checks as SC
    deg = locations2degrees(SC.CABLE_LATLON[0], SC.CABLE_LATLON[1], float(ev["lat"]), float(ev["lon"]))
    return TauPyModel("iasp91").get_travel_times(source_depth_in_km=max(float(ev["depth"]), 0.0),
                                                distance_in_degree=deg, phase_list=["ttp"])[0].time


def far_run():
    import joblib
    import predict_das as PD
    import stack_checks as SC
    from evaluate import wilson
    os.makedirs(FAR_DIR, exist_ok=True)
    c = pd.read_csv("data/catalogs/catalog_scan.csv", parse_dates=["time"])
    eqs = c[(c["dataset"] == "Ridgecrest") & (c["cat"] == "eq")].sort_values("time")
    in41 = set(PD.test_events()["file"].str.replace(".h5", "", regex=False))
    log = []
    for _, ev in eqs.iterrows():
        eid = str(ev["id"])
        base = dict(event=eid, mag=ev["mag"], dist_km=round(float(ev["dist_km"])))
        if eid in in41:
            log.append(dict(base, status="excluded: already among the 41"))
            continue
        path = os.path.join(FAR_DIR, f"{eid}.h5")
        if not os.path.exists(path):  # restartable: converted windows are kept
            origin = pd.Timestamp(ev["time"]).tz_localize(None)
            begin = origin + pd.Timedelta(seconds=taup_p(ev) - 45.0)
            try:
                write(path, convert(begin), ev, origin, begin)
            except RuntimeError:
                log.append(dict(base, status="not scored: no data (hour file missing)"))
                continue
        print(f"{eid}: M{ev['mag']} {float(ev['dist_km']):.0f} km converted", flush=True)

    SC.DATASETS["rc_cont_far"] = SC.ROOT / "data" / "ridgecrest_continuous" / "far"
    sys.argv = ["stack_checks.py", "--dataset", "rc_cont_far"]
    with contextlib.redirect_stdout(io.StringIO()):
        SC.main()
    chk = pd.read_csv("data/stack_checks_rc_cont_far.csv")
    models = joblib.load(SR_MODELS)
    for _, r in chk.iterrows():
        eid = r["file"].replace(".h5", "")
        onset_ok = bool(np.isfinite(r["onset_minus_P_s"]) and abs(r["onset_minus_P_s"]) <= 2)
        raw = bool(r["fits_window"]) and r["ratio_at_P"] >= 1.2 * r["fake_same_file_max"] and onset_ok
        cor = bool(r["fits_window"]) and r["ratio_at_P"] / GAP >= 1.2 * r["fake_same_file_max"] and onset_ok
        row = dict(event=eid, mag=r["mag"], dist_km=r["dist_km"], fits_window=r["fits_window"],
                   ratio_at_P=r["ratio_at_P"], ratio_div_gap=round(r["ratio_at_P"] / GAP, 2),
                   best_fake=r["fake_same_file_max"], onset_minus_P_s=r["onset_minus_P_s"],
                   strict_raw=raw, strict_div_gap=cor)
        if not (raw and cor):
            why = ("window does not fit" if not r["fits_window"] else
                   "no onset found" if not np.isfinite(r["onset_minus_P_s"]) else
                   "onset more than 2 s from P" if not onset_ok else
                   "ratio below 1.2x best fake" if not raw else "ratio below 1.2x best fake after /1.22")
            log.append(dict(row, status=f"not scored: {why}"))
            continue
        f = PD.block_features(os.path.join(FAR_DIR, r["file"]), float(r["p_s"]))
        if f.empty:
            log.append(dict(row, status="not scored: no detected block"))
            continue
        p = float(np.mean([np.median(m.predict_proba(f[PD.FEATURES_11])[:, 1]) for m in models]))
        log.append(dict(row, status="scored", n_blocks=len(f), prob_une=round(p, 3), pred="UNE" if p > 0.5 else "EQ"))

    res = pd.DataFrame(log).sort_values(["status", "dist_km"])
    res.to_csv(FAR_OUT, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(res.to_string(index=False))
    print("\nstatus counts:", res["status"].value_counts().to_dict())
    s = res[res["status"] == "scored"]
    for name, g in (("all scored", s), ("90-200 km", s[s["dist_km"] < 200]), (">200 km", s[s["dist_km"] >= 200])):
        k, n = int((g["pred"] == "EQ").sum()), len(g)
        if n:
            lo, hi = wilson(k, n)
            print(f"{name}: {k}/{n} labeled EQ = {100 * k / n:.1f}% (Wilson 95% CI {100 * lo:.1f}-{100 * hi:.1f})")
        else:
            print(f"{name}: none scored")
    print("saved", FAR_OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--far", action="store_true")
    args = ap.parse_args()
    if args.far:
        far_run()
    else:
        os.makedirs(args.out, exist_ok=True)
        for eid in args.events:
            ev = event_row(eid)
            origin = pd.Timestamp(ev["time"]).tz_localize(None)
            begin = origin - pd.Timedelta(seconds=PRE)
            data = convert(begin)
            path = os.path.join(args.out, f"{eid}.h5")
            write(path, data, ev, origin, begin)
            print(f"{eid}: {data.shape} at {FS} Hz from {begin} -> {path}", flush=True)
