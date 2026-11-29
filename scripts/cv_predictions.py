"""Set C cross-validation: seismometer EQ vs UNE under 5 deg, only station-years that recorded both classes after the
SNR rule. 5-fold GroupKFold by event (seed 0), 11 features; saves one prediction per held-out trace for the
confusion matrix in make_slide_figures.py. Fold accuracy should come out at 87.6 +/- 6.2%.
Usage: python scripts/cv_predictions.py [--out path]   -> data/predictions/setc_cv_predictions.csv
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.compare import FEATURES_11

OUT = "data/predictions/setc_cv_predictions.csv"
N_FOLDS, SEED = 5, 0


def year_of(evid):
    return int(str(evid).replace("EQ", "")[:4])


def rf():
    return RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1)


def set_c():
    une = pd.read_csv("data/features/gtune_une.csv")
    eq = pd.read_csv("data/features/eq.csv")
    m = pd.read_hdf("data/gtune/eqs_matched.h5", "df")
    keys = set(zip(m["evid"].astype(str), m["net"], m["station"]))
    eq = eq[[k in keys for k in zip(eq["event_id"].astype(str), eq["net"], eq["station"])]]  # matched EQs only
    df = pd.concat([une[une["dist_deg"] < 5], eq], ignore_index=True)
    df["event_id"] = df["event_id"].astype(str)
    df["y"] = (df["label"] == "UNE").astype(int)
    df["year"] = df["event_id"].apply(year_of)
    df = df.dropna(subset=FEATURES_11)
    d = df[df["snr_pass"].astype(bool)]
    sy = d.groupby(["station", "year"])["label"].nunique()
    both = set(sy[sy == 2].index)  # station-years that saw both classes
    return d[pd.Series(list(zip(d["station"], d["year"])), index=d.index).isin(both)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    C = set_c()
    print("set C:", C["label"].value_counts().to_dict())

    rows, accs = [], []
    near = (C["dist_deg"] < 5).to_numpy()
    gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(gkf.split(C, C["y"], groups=C["event_id"])):
        tr, te = tr[near[tr]], te[near[te]]
        p = rf().fit(C[FEATURES_11].iloc[tr], C["y"].iloc[tr]).predict(C[FEATURES_11].iloc[te])
        accs.append((p == C["y"].iloc[te].to_numpy()).mean())
        rows.append(C.iloc[te][["event_id", "net", "station", "year", "dist_deg", "label"]].assign(
            fold=fold, pred=np.where(p == 1, "UNE", "EQ")))

    out = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    a = np.array(accs) * 100
    print(f"fold accuracy {a.mean():.1f} +/- {a.std():.1f}; pooled {(out['pred'] == out['label']).mean():.1%} "
          f"of {len(out)}")
    print(pd.crosstab(out["label"], out["pred"]))
    print("saved", args.out)
