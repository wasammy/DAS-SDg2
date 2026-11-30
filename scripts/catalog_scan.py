"""Catalog scan for three continuous DAS datasets (Ridgecrest, FORESEE, Stanford-1-Campus): blasts/explosions and
far earthquakes (M>=3 at 90-555 km) from ComCat plus SCEDC/NCEDC, distance to the nearest channel. No data downloads.
Usage: python scripts/catalog_scan.py [--out data/catalogs/catalog_scan.csv]
"""
import argparse
import io
import os
import time

import numpy as np
import pandas as pd
import requests

OUT = "data/catalogs/catalog_scan.csv"
BLAST_TYPES = ["quarry blast", "explosion", "mining explosion", "chemical explosion", "experimental explosion",
               "nuclear explosion", "industrial explosion", "rock burst", "quarry"]
COMCAT = "https://earthquake.usgs.gov/fdsnws/event/1/query"
REGIONAL = {"SCEDC": "https://service.scedc.caltech.edu/fdsnws/event/1/query",
            "NCEDC": "https://service.ncedc.org/fdsnws/event/1/query"}
MAX_EQ_KM = 555.0  # 5 deg, the model's training range
SCEDC_ET = {"eq": "earthquake", "qb": "quarry blast", "ex": "explosion", "nt": "nuclear explosion",
            "sn": "sonic boom", "uk": "unknown", "st": "other", "ce": "chemical explosion"}


def cable(name):
    if name == "Ridgecrest":
        return pd.read_csv("data/ridgecrest_north/meta/das_info.csv")[["latitude", "longitude"]].to_numpy()
    if name == "FORESEE":
        return np.loadtxt("data/foresee/foresee_ch_loc.txt")
    return pd.read_csv("data/stanford/Stanford-1-Campus-geometry.csv")[["lat", "long"]].to_numpy()


def dist_km(lat, lon, pts):
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(pts[:, 0]), np.radians(pts[:, 1])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float((2 * 6371.0 * np.arcsin(np.sqrt(a))).min())


def comcat(params):
    r = requests.get(COMCAT, params={**params, "format": "geojson", "limit": 20000}, timeout=120)
    r.raise_for_status()
    rows = []
    for f in r.json()["features"]:
        p, g = f["properties"], f["geometry"]["coordinates"]
        rows.append(dict(time=pd.Timestamp(p["time"], unit="ms"), lat=g[1], lon=g[0], depth=g[2], mag=p["mag"],
                         magtype=p["magType"], type=p["type"], id=f["id"], src="ComCat"))
    return pd.DataFrame(rows)


def regional(name, start, end, lat, lon, radius_deg, step_days):
    # both services reject eventtype, so pull everything in weekly/monthly chunks and filter after
    out = []
    edges = pd.date_range(start, end, freq=f"{step_days}D").append(pd.DatetimeIndex([pd.Timestamp(end)])).unique()
    for a, b in zip(edges[:-1], edges[1:]):
        q = dict(starttime=a.strftime("%Y-%m-%dT%H:%M:%S"), endtime=b.strftime("%Y-%m-%dT%H:%M:%S"),
                 latitude=lat, longitude=lon, maxradius=radius_deg, format="text")
        r = requests.get(REGIONAL[name], params=q, timeout=300)
        if r.status_code == 204 or not r.text.strip():
            continue
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text.lstrip("#")), sep="|", skipinitialspace=True)
        d.columns = [c.strip() for c in d.columns]
        if name == "SCEDC":
            typ = d["ET"].astype(str).str.strip().map(lambda c: SCEDC_ET.get(c, c))
            lon_ = d["Longtitude"]  # sic, SCEDC's header
            t = pd.to_datetime(d["Time"].astype(str).str.strip(), format="%Y/%m/%d %H:%M:%S.%f")
        else:
            typ = d["EventType"].astype(str).str.strip()
            lon_ = d["Longitude"]
            t = pd.to_datetime(d["Time"], format="ISO8601")
        out.append(pd.DataFrame(dict(time=t, lat=d["Latitude"], lon=lon_, depth=d["Depth/km"], mag=d["Magnitude"],
                                     magtype=d["MagType"].astype(str).str.strip(), type=typ,
                                     id=d["EventID"].astype(str).str.strip(), src=name)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def query(name, start, end, radius_km, types=None, minmag=None, regional_net=None):
    pts = cable(name)
    c = pts.mean(axis=0)
    base = dict(starttime=start, endtime=end, latitude=c[0], longitude=c[1], maxradiuskm=radius_km + 15)
    if minmag is not None:
        base["minmagnitude"] = minmag
    parts = []
    for t in (types or [None]):
        q = dict(base, **({"eventtype": t} if t else {}))
        try:
            parts.append(comcat(q))
        except Exception as e:
            print(f"  ComCat {t}: {type(e).__name__} {str(e)[:100]}")
        time.sleep(0.3)
    if regional_net:
        try:
            rg = regional(regional_net, start, end, c[0], c[1], (radius_km + 15) / 111.19, 7 if regional_net == "SCEDC" else 30)
            print(f"  {regional_net}: {len(rg)} events of all types in the radius; types {rg['type'].value_counts().to_dict() if len(rg) else {}}")
            parts.append(rg)
        except Exception as e:
            print(f"  {regional_net}: {type(e).__name__} {str(e)[:150]}")
    d = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    if d.empty:
        return d
    d["time"] = pd.to_datetime(d["time"]).dt.tz_localize(None)
    d["dist_km"] = [dist_km(a, b, pts) for a, b in zip(d["lat"], d["lon"])]
    d = d.sort_values(["time", "src"]).reset_index(drop=True)
    keep, last = [], []
    for i, r in d.iterrows():  # same event in two catalogs = within 2 s and 5 km
        dup = any(abs((r["time"] - s["time"]).total_seconds()) < 2 and abs(r["dist_km"] - s["dist_km"]) < 5 for s in last)
        if not dup:
            keep.append(i)
        last = [s for s in last if (r["time"] - s["time"]).total_seconds() < 5] + [r]
    d = d.loc[keep]
    if types == BLAST_TYPES:
        d = d[d["type"].str.lower().isin([t.lower() for t in BLAST_TYPES])]
    return d.reset_index(drop=True)


def report(title, d, lo=0.0, hi=np.inf, top=5):
    d = d[(d["dist_km"] >= lo) & (d["dist_km"] <= hi)]
    print(f"\n## {title}: {len(d)} events")
    if d.empty:
        return d
    print("  by type:", d["type"].value_counts().to_dict(), "| by catalog:", d["src"].value_counts().to_dict())
    print(f"  distance {d['dist_km'].min():.1f}-{d['dist_km'].max():.1f} km; at >= 20 km: {(d['dist_km'] >= 20).sum()}; "
          f"magnitude {d['mag'].min()}-{d['mag'].max()}")
    for _, r in d.sort_values("mag", ascending=False).head(top).iterrows():
        print(f"    {r['time']:%Y-%m-%d %H:%M:%S}  M{r['mag']:.2f} {r['magtype']:<3} {r['type']:<16} {r['dist_km']:6.1f} km  "
              f"{r['lat']:.3f},{r['lon']:.3f} depth {r['depth']} [{r['id']}, {r['src']}]")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    out = []
    print("# Ridgecrest continuous (2020-06-23 to 2020-07-29)")
    b = query("Ridgecrest", "2020-06-23", "2020-07-30", 200, types=BLAST_TYPES, regional_net="SCEDC")
    out.append(report("Ridgecrest blasts/explosions within 200 km", b, 0, 200).assign(dataset="Ridgecrest", cat="blast"))
    e = query("Ridgecrest", "2020-06-23", "2020-07-30", MAX_EQ_KM, types=["earthquake"], minmag=3.0)
    out.append(report(f"Ridgecrest earthquakes M>=3 at 90-{MAX_EQ_KM:.0f} km", e[e["type"] == "earthquake"] if len(e) else e,
                      90, MAX_EQ_KM).assign(dataset="Ridgecrest", cat="eq"))

    print("\n# FORESEE (2019-04-05 to 2020-03-14)")
    b = query("FORESEE", "2019-04-05", "2020-03-15", 300, types=BLAST_TYPES)
    out.append(report("FORESEE blasts/explosions within 300 km", b, 0, 300).assign(dataset="FORESEE", cat="blast"))

    print("\n# Stanford-1-Campus (2016-09-01 to 2019-03-31)")
    b = query("Stanford", "2016-09-01", "2019-04-01", 100, types=BLAST_TYPES, regional_net="NCEDC")
    out.append(report("Stanford quarry blasts within 100 km", b, 0, 100).assign(dataset="Stanford", cat="blast"))
    e = query("Stanford", "2016-09-01", "2019-04-01", MAX_EQ_KM, types=["earthquake"], minmag=3.0)
    out.append(report(f"Stanford earthquakes M>=3 at 90-{MAX_EQ_KM:.0f} km", e[e["type"] == "earthquake"] if len(e) else e,
                      90, MAX_EQ_KM).assign(dataset="Stanford", cat="eq"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.concat([o for o in out if len(o)], ignore_index=True).to_csv(args.out, index=False)
    print("\nsaved", args.out)
