"""Fetch verified centroids (OSM Nominatim) & NASA POWER daily weather (2009-01-01 to 2025-05-31)
for all 31 harmonized agricultural districts of Tamil Nadu (excludes urban Chennai 568).

For the 5 post-2019 split parent districts (574, 579, 592, 595, 596), computes the
pre-2019 harmonized region centroid by averaging the parent + child administrative
district centroids (and cross-checks against CGWB station median lat/lon if present).
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
PHASE1_CW = ROOT / "data" / "interim" / "tn_district_crosswalk.csv"
RAW_P2 = ROOT / "data" / "raw" / "phase2"
INTERIM_DIR = ROOT / "data" / "interim"
RAW_NASA = RAW_P2 / "nasa_power"
CGWB_RAW = RAW_P2 / "cgwb_tn_raw.csv"

NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMS = "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M,WS2M,ALLSKY_SFC_SW_DWN,GWETTOP,GWETROOT"
START_DATE = "20090101"
END_DATE = "20250531"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
HDR = {"User-Agent": "AgroMatch-Academic-Research/1.0 (BTech-Project)"}


def fetch_nominatim_centroid(name: str) -> tuple[float, float, str, str]:
    """Query OSM Nominatim for a Tamil Nadu district administrative boundary center."""
    queries = [
        f"{name} district, Tamil Nadu, India",
        f"{name}, Tamil Nadu, India",
    ]
    for q in queries:
        for attempt in range(1, 4):
            try:
                r = requests.get(
                    NOMINATIM_URL,
                    params={"q": q, "format": "json", "limit": 3, "countrycodes": "in"},
                    headers=HDR,
                    timeout=20,
                )
                r.raise_for_status()
                items = r.json()
                # Prefer administrative district boundary
                chosen = None
                for it in items:
                    if it.get("addresstype") in ("state_district", "county") or it.get("type") == "administrative":
                        chosen = it
                        break
                if chosen is None and items:
                    chosen = items[0]
                if chosen is not None:
                    return (
                        float(chosen["lat"]),
                        float(chosen["lon"]),
                        str(chosen.get("display_name", "")),
                        str(chosen.get("addresstype", chosen.get("type", ""))),
                    )
                break
            except Exception:
                time.sleep(2 * attempt)
        time.sleep(1.1)
    raise RuntimeError(f"Could not geocode Tamil Nadu district: {name}")


def build_centroids() -> pd.DataFrame:
    cw = pd.read_csv(PHASE1_CW, dtype=str)
    cw_ag = cw[cw["is_urban_chennai"] != "True"].copy()
    raw_cache = RAW_P2 / "osm_districts_37_raw.csv"

    if raw_cache.exists():
        d37 = pd.read_csv(raw_cache, dtype={"lgd_district_code": str, "harmonized_parent_lgd_code": str})
        print(f"Loaded cached {raw_cache} ({len(d37)} rows)")
    else:
        recs = []
        for _, row in cw_ag.sort_values("lgd_district_code").iterrows():
            code = str(row["lgd_district_code"])
            name = str(row["lgd_district_name"])
            # Note: Thoothukudi/Kancheepuram/Viluppuram queries work well under LGD or alt names
            qname = "Thoothukudi" if code == "594" else ("The Nilgiris" if code == "587" else name)
            lat, lon, disp, atype = fetch_nominatim_centroid(qname)
            recs.append({
                "lgd_district_code": code,
                "lgd_district_name": name,
                "harmonized_parent_lgd_code": str(row["harmonized_parent_lgd_code"]),
                "harmonized_parent_name": str(row["harmonized_parent_name"]),
                "is_post_2019_split": row["is_post_2019_split"],
                "lat": lat,
                "lon": lon,
                "osm_addresstype": atype,
                "osm_display_name": disp,
            })
            print(f"  [{code}] {name:16s} -> ({lat:.4f}, {lon:.4f}) [{atype}]")
            time.sleep(1.1)
        d37 = pd.DataFrame(recs)
        d37.to_csv(raw_cache, index=False)

    # Sanity bounds check for Tamil Nadu (lat 8.0..13.6, lon 76.2..80.4)
    bad = d37[(d37["lat"] < 8.0) | (d37["lat"] > 13.6) | (d37["lon"] < 76.2) | (d37["lon"] > 80.4)]
    assert len(bad) == 0, f"Out-of-bounds TN centroids: {bad[['lgd_district_code','lgd_district_name','lat','lon']]}"

    # Aggregate 37 districts -> 31 harmonized pre-2019 parent centroids
    d31 = (
        d37.groupby(["harmonized_parent_lgd_code", "harmonized_parent_name"], as_index=False)
        .agg(
            osm_lat=("lat", "mean"),
            osm_lon=("lon", "mean"),
            n_merged_districts=("lgd_district_code", "nunique"),
            merged_members=("lgd_district_name", lambda s: "; ".join(sorted(s))),
        )
        .rename(columns={
            "harmonized_parent_lgd_code": "harmonized_dist_code",
            "harmonized_parent_name": "harmonized_dist_name",
        })
    )

    # Cross-check against CGWB groundwater station median lat/lon (pure sanity check!)
    if CGWB_RAW.exists():
        cg = pd.read_csv(CGWB_RAW, usecols=["district_code", "latitude", "longitude"])
        cg["dc"] = cg["district_code"].dropna().map(lambda x: str(int(float(x))))
        # Map any child codes back to parent (CGWB already uses 32 pre-2019 districts)
        p_map = dict(zip(cw["lgd_district_code"].astype(str), cw["harmonized_parent_lgd_code"].astype(str)))
        cg["parent"] = cg["dc"].map(p_map)
        cg_med = cg.groupby("parent", as_index=False).agg(
            cgwb_med_lat=("latitude", "median"),
            cgwb_med_lon=("longitude", "median"),
        )
        d31 = d31.merge(cg_med, left_on="harmonized_dist_code", right_on="parent", how="left").drop(columns=["parent"])
        d31["diff_km_osm_vs_cgwb"] = np.sqrt(
            ((d31["osm_lat"] - d31["cgwb_med_lat"]) * 111.0) ** 2
            + ((d31["osm_lon"] - d31["cgwb_med_lon"]) * 111.0 * np.cos(np.radians(d31["osm_lat"]))) ** 2
        )
    d31["lat"] = d31["osm_lat"].round(5)
    d31["lon"] = d31["osm_lon"].round(5)
    d31 = d31.sort_values("harmonized_dist_code").reset_index(drop=True)
    assert len(d31) == 31, f"Expected 31 parent districts, got {len(d31)}"
    d31.to_csv(INTERIM_DIR / "tn_district_centroids_31.csv", index=False)
    print(f"Saved tn_district_centroids_31.csv ({len(d31)} districts)")
    return d31


def fetch_nasa_power_one(code: str, name: str, lat: float, lon: float) -> pd.DataFrame:
    out_csv = RAW_NASA / f"{code}_{name.replace(' ', '_')}.csv"
    if out_csv.exists() and out_csv.stat().st_size > 10000:
        text = out_csv.read_text(encoding="utf-8")
    else:
        params = {
            "parameters": NASA_PARAMS,
            "community": "AG",
            "longitude": round(lon, 4),
            "latitude": round(lat, 4),
            "start": START_DATE,
            "end": END_DATE,
            "format": "CSV",
        }
        last_err = None
        text = ""
        for attempt in range(1, 5):
            try:
                r = requests.get(NASA_URL, params=params, timeout=60)
                r.raise_for_status()
                text = r.text
                if "-END HEADER-" not in text:
                    raise RuntimeError("Missing -END HEADER- marker in NASA POWER CSV")
                out_csv.write_text(text, encoding="utf-8")
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2 * attempt)
        else:
            raise RuntimeError(f"NASA POWER failed for {code} {name}: {last_err}")
        time.sleep(0.35)

    body = text.split("-END HEADER-", 1)[1].lstrip()
    df = pd.read_csv(io.StringIO(body))
    # Build date from YEAR + DOY
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-" + df["DOY"].astype(str).str.zfill(3),
        format="%Y-%j",
    )
    param_cols = NASA_PARAMS.split(",")
    for col in param_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= -990, col] = np.nan
    df["harmonized_dist_code"] = str(code)
    df["harmonized_dist_name"] = name
    df["centroid_lat"] = lat
    df["centroid_lon"] = lon
    return df[["harmonized_dist_code", "harmonized_dist_name", "date", "YEAR", "DOY", "centroid_lat", "centroid_lon"] + param_cols]


def main() -> None:
    RAW_NASA.mkdir(parents=True, exist_ok=True)
    d31 = build_centroids()
    frames = []
    param_cols = NASA_PARAMS.split(",")
    print(f"\nFetching NASA POWER daily ({START_DATE}..{END_DATE}) for 31 districts...")
    for _, r in d31.iterrows():
        df = fetch_nasa_power_one(str(r["harmonized_dist_code"]), str(r["harmonized_dist_name"]), float(r["lat"]), float(r["lon"]))
        n_miss = int(df[param_cols].isna().sum().sum())
        print(f"  [{r['harmonized_dist_code']}] {r['harmonized_dist_name']:16s} | rows={len(df)} | missing_cells={n_miss}")
        frames.append(df)

    daily = pd.concat(frames, ignore_index=True).sort_values(["harmonized_dist_code", "date"]).reset_index(drop=True)
    out_pq = INTERIM_DIR / "tn_weather_daily_nasa.parquet"
    daily.to_parquet(out_pq, index=False)
    print(f"\nSaved {out_pq}: {len(daily):,} rows | {daily['date'].min().date()}..{daily['date'].max().date()} | dists={daily['harmonized_dist_code'].nunique()}")
    print("Missing values per parameter:")
    print(daily[param_cols].isna().sum().to_dict())


if __name__ == "__main__":
    main()
