#!/usr/bin/env python3
"""
SHINE analysis export for the Merrimack Valley build (fork-only).

Reads the canonical parcel parquet written by run_merrimackvalley.py and writes a compact,
geometry-free table that downstream SHINE work (land lead lists, site screens, market stats)
can load without GDAL or the 100 MB+ parcel file:

  shine-exports/mv-parcels-lite.parquet   one row per lot: town, parcel id, address, use,
                                          category, acres, values, $/sqft, lat/lon, the 300 m
                                          neighbourhood median land $/sqft, flags
  shine-exports/mv-town-stats.csv         per-town totals and medians
  shine-exports/README.md                 field notes + build stamp

Usage:  python data/jurisidictions/export_merrimackvalley_shine.py [--out shine-exports]
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/jurisidictions/data/merrimackvalley/merrimackvalley-ma-parcels.parquet"
MA_EPSG = 26986  # NAD83 / Massachusetts Mainland (metres)
SQFT_PER_ACRE = 43560.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "shine-exports"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    g = gpd.read_parquet(SRC)
    rp = g.geometry.representative_point()
    ll = gpd.GeoSeries(rp, crs=g.crs)
    xy_m = ll.to_crs(MA_EPSG)
    xy = np.column_stack([xy_m.x.to_numpy(), xy_m.y.to_numpy()])

    psf = pd.to_numeric(g["land_value_per_sqft"], errors="coerce").to_numpy()
    nb = cKDTree(xy).query_ball_point(xy, r=300)
    med = np.array([np.nanmedian(psf[i]) if len(i) else np.nan for i in nb])
    n_nb = np.array([len(i) - 1 for i in nb])

    lite = pd.DataFrame({
        "town": g["jurisdiction"],
        "parcel_id": g["parcel_id"],
        "address": g["address"],
        "fiscal_year": g["fiscal_year"],
        "use_code": g["use_code"],
        "use_desc": g["use_desc"],
        "category": g["property_land_use_category"],
        "refined": g["property_land_use_refined"],
        "acres": g["land_area_acres"].round(4),
        "area_source": g["area_source"],
        "land_value": g["current_full_land_value"].round(0),
        "assessor_land_value": g["assessor_land_value"].round(0),
        "building_value": g["improvement_value"].round(0),
        "total_value": g["full_market_value"].round(0),
        "land_psf": np.round(psf, 2),
        "land_per_acre": (g["current_full_land_value"] / g["land_area_acres"]).round(0),
        "nbhd_median_land_psf_300m": np.round(med, 2),
        "nbhd_parcels_300m": n_nb,
        "impr_land_ratio": pd.to_numeric(g["IMPR_LAND_RATIO"], errors="coerce").round(3),
        "condo_land_imputed": g["condo_land_imputed"],
        "likely_remnant": g["likely_remnant"],
        "n_condo_units": g["n_condo_units"],
        "lat": ll.y.round(6),
        "lon": ll.x.round(6),
    })
    lite.to_parquet(out / "mv-parcels-lite.parquet", index=False, compression="zstd")

    t = lite.groupby("town").agg(
        lots=("parcel_id", "size"),
        fiscal_year=("fiscal_year", "max"),
        acres=("acres", "sum"),
        land_value=("land_value", "sum"),
        total_value=("total_value", "sum"),
        median_land_psf=("land_psf", "median"),
        vacant_lots=("refined", lambda s: int((s == "Vacant").sum())),
        underdeveloped_lots=("refined", lambda s: int((s == "Underdeveloped").sum())),
    ).reset_index()
    t["land_share_of_value"] = (t["land_value"] / t["total_value"]).round(3)
    t.to_csv(out / "mv-town-stats.csv", index=False)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (out / "README.md").write_text(
        f"# SHINE exports: Merrimack Valley parcels\n\nBuilt {stamp} from MassGIS Level 3 "
        f"(23 towns, {len(lite):,} taxable lots).\n\n"
        "- `land_value` includes estimated condo land where `condo_land_imputed = 1` "
        "(assessor figure in `assessor_land_value`).\n"
        "- `refined`: Vacant / Underdeveloped / Parking Lot, else blank (built).\n"
        "- `nbhd_median_land_psf_300m`: median land $/sqft of lots within 300 m.\n"
        "- `lat`/`lon`: a point inside the lot (not a survey location).\n"
        "- Assessed values, not appraisals; boundaries are tax-map parcels, not surveys.\n")
    print(f"wrote {len(lite):,} rows -> {out}")


if __name__ == "__main__":
    main()
