import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import joblib

from src.das_convert import velocity_to_strain_rate
from src.preprocess import preprocess_trace
from src.features import extract_features, RF_V2_FEATURES
from src.training_set import load_gtune
from predict_das import ensemble_models

FEATURES_11 = [f for f in RF_V2_FEATURES if f not in ("peak", "crest_factor")]
P_SECONDS = 10.0   # matches P_OFFSET_S in src/training_set.py

held = pd.read_csv("data/features/heldout_une.csv")
held["event_id"] = held["event_id"].astype(str)
gt = load_gtune()
gt["evid"] = gt["evid"].astype(str)

feats, meta = [], []
for _, h in held.iterrows():
    c = gt[(gt.evid == h.event_id) & (gt.net == h.net) & (gt.station == h.station)]
    if c.empty:
        print("NOT FOUND:", h.event_id, h.net, h.station); continue
    horiz = c[~c.chn.astype(str).str.upper().str.endswith("Z")]
    r = (horiz if len(horiz) else c).iloc[0]
    fs = float(r.sampling_rate)
    v = np.asarray(r.waveform, dtype=float)
    sr = velocity_to_strain_rate(v, fs)          # raw rate, before any filtering; not integrated
    try:
        w, _ = preprocess_trace(sr, fs, p_index=int(round(P_SECONDS * fs)))
    except ValueError as e:
        print("SKIPPED", h.event_id, h.station, e); continue
    f = extract_features(w)
    feats.append({k: f[k] for k in FEATURES_11})
    meta.append(dict(event_id=h.event_id, net=h.net, station=h.station,
                     chn=r.chn, dist_deg=h.dist_deg))

X = pd.DataFrame(feats)[FEATURES_11]
M = pd.DataFrame(meta)
M["bin"] = pd.cut(M.dist_deg, [0, 5, 10, 20], right=False, labels=["<5", "5-10", "10-20"]).astype(str)
print(f"scored {len(X)} of {len(held)} traces; channels used: {M.chn.astype(str).value_counts().to_dict()}")

def load_models(path):
    m = joblib.load(path)
    return list(m) if isinstance(m, (list, tuple)) else [m]

print("training the committed velocity-trained ensemble (50 models)...")
vel_ens = ensemble_models()

models = [("strain-rate-trained ensemble (headline)", load_models("data/models/rf_lt5_srtrained_ensemble.joblib"), "srtrained"),
          ("velocity-trained ensemble_models()", vel_ens, "velocity_ensemble"),
          ("rf_lt5.joblib (v2 file)", load_models("data/models/rf_lt5.joblib"), "rf_lt5")]

def summarize(df):
    g = df.groupby("event_id").prob_une
    mean = g.mean()
    frac = g.apply(lambda s: (s > 0.5).mean())
    return dict(traces=len(df), traces_UNE=int((df.prob_une > 0.5).sum()),
                events=len(mean), events_UNE_meanprob=int((mean > 0.5).sum()),
                events_UNE_majority=int((frac > 0.5).sum()))

groups = [("MAIN: <5 deg", M.bin == "<5"), ("all 27", M.bin.notna()),
          ("5-10 deg", M.bin == "5-10"), ("10-20 deg", M.bin == "10-20")]

rows = []
for label, ms, tag in models:
    p = np.mean([m.predict_proba(X)[:, 1] for m in ms], axis=0)
    D = M.assign(prob_une=p, dataset="synthetic", true="UNE", pred=np.where(p > 0.5, "UNE", "EQ"))
    D[["event_id", "dataset", "true", "pred", "prob_une", "net", "station", "chn", "dist_deg", "bin"]] \
        .to_csv(f"results_test5_{tag}_per_trace.csv", index=False)
    D.groupby("event_id").agg(prob_une=("prob_une", "mean"), n_traces=("prob_une", "size"),
                              min_dist=("dist_deg", "min")).round(3) \
        .to_csv(f"results_test5_{tag}_per_event.csv")
    for gname, mask in groups:
        rows.append(dict(model=label, group=gname, **summarize(D[mask.values])))

S = pd.DataFrame(rows)
S.to_csv("results_test5_summary.csv", index=False)
print("\n=== SUMMARY (send this table) ===")
print(S.to_string(index=False))