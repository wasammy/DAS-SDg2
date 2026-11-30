"""PoroTomo DAG-2 check with the frozen rules: 50-channel blocks over the 6 files around the TauP P (same as
substack(filtered=False) on the joined record, built in two passes to save memory), our block detection rule at the
catalog P, and the existing onset check. Result: no onset, so DAG-2 is not detected and not scored.
Usage: python scripts/porotomo_inspect.py   -> prints the checks, saves data/porotomo/dag2_blocks_50ch.npy
"""
import glob
import sys
from datetime import datetime

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path[:0] = [".", "scripts"]
from stack_checks import after_before, fake_splits_before, observed_onset
from src.preprocess import bandpass

DATA = "data/porotomo"
FS, GROUP = 1000.0, 50
P_UTC = datetime(2018, 12, 19, 18, 46, 53, 419000)  # USGS origin 18:45:57.208 + iasp91 Pn 56.21 s (394 km)
RATIO_FACTOR = 1.2


def read(p):
    with h5py.File(p, "r") as f:
        s = f["DasRawData/DasTimeArray"].attrs["StartTime"]
        s = s.decode() if isinstance(s, bytes) else str(s)
        return f["DasRawData/RawData"][:].astype(np.float64), datetime.strptime(s.rstrip("Z")[:26], "%Y-%m-%dT%H:%M:%S.%f")


def blocks_50(files):
    # pass 1: each channel's mean and std over the whole joined record, pass 2: normalized block averages
    s1 = s2 = None
    n = 0
    for p in files:
        d, _ = read(p)
        s1 = d.sum(axis=0) if s1 is None else s1 + d.sum(axis=0)
        s2 = (d ** 2).sum(axis=0) if s2 is None else s2 + (d ** 2).sum(axis=0)
        n += d.shape[0]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    live = np.isfinite(std) & (std > 1e-12)
    g = len(mean) // GROUP
    parts = []
    for p in files:
        d, _ = read(p)
        z = np.where(live, (d - mean) / np.where(live, std, 1), 0.0)
        cnt = np.array([live[i * GROUP:(i + 1) * GROUP].sum() for i in range(g)])
        parts.append(np.stack([z[:, i * GROUP:(i + 1) * GROUP].sum(axis=1) for i in range(g)]) / np.maximum(cnt, 1)[:, None])
    return np.concatenate(parts, axis=1), int((~live).sum())


def n_detected(filt, split):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = after_before(filt, FS, split)
        fk = np.array([after_before(filt, FS, s) for s in fake_splits_before(split)])
    return r >= RATIO_FACTOR * fk.max(axis=0), r, fk


if __name__ == "__main__":
    files = sorted(glob.glob(f"{DATA}/SILIXA_*.h5"))
    t0 = read(files[0])[1]
    blocks, dead = blocks_50(files)
    np.save(f"{DATA}/dag2_blocks_50ch.npy", blocks.astype(np.float32))
    p_s = (P_UTC - t0).total_seconds()
    print(f"{len(files)} files, {blocks.shape[1] / FS:.0f} s from {t0.time()} UTC, {blocks.shape[0]} blocks of {GROUP}, "
          f"{dead} dead channels; TauP P at {p_s:.2f} s")

    filt = np.array([bandpass(b, FS) for b in blocks])
    det, r, fk = n_detected(filt, p_s)
    print(f"block rule at P: {det.sum()} of {len(det)} blocks pass ({list(np.nonzero(det)[0])}); ratio at P median "
          f"{np.nanmedian(r):.2f}, best fake median {np.nanmedian(fk.max(axis=0)):.2f}")
    print("same rule at no-signal times before P (time: blocks passing, fake windows):",
          [(x, int(n_detected(filt, x)[0].sum()), len(fake_splits_before(x))) for x in (20, 25, 30, 35, 40, 45, 50, 55)])

    t = np.arange(blocks.shape[1]) / FS
    e = sosfiltfilt(butter(4, [2.0, 40.0], btype="bandpass", fs=FS, output="sos"), blocks, axis=1) ** 2
    env = np.median(e / np.median(e, axis=1, keepdims=True), axis=0)
    w = int(0.5 * FS)
    env = np.convolve(env, np.ones(w) / w, mode="same")
    on = observed_onset(t[w:-w], env[w:-w], p_s)
    print(f"onset check (2-40 Hz energy, median over blocks): {'none found' if np.isnan(on) else f'{on - p_s:+.2f} s from P'}"
          f" -> DAG-2 {'fails' if np.isnan(on) or abs(on - p_s) > 2 else 'passes'} the strict rule")
