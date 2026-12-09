#!/usr/bin/env python3
"""
Build the Merrimack Valley (MA) canonical parcel parquet: 23 towns from MassGIS Level 3.

ONE CivicMapper city (`merrimackvalley`, `merrimackvalley-ma-parcels.*`) stitched from 23
Massachusetts municipalities in Essex and northern Middlesex counties: the Greater Boston
(run_boston.py) pattern. Each parcel carries `jurisdiction` (its town), which drives the region
toggle and the per-town land totals in the bake metadata.

Why not the county primitive (skill §0)? county_registry/build_county run through tx_pipeline,
which is Texas-only today (STATE_FIPS = {"tx"}). Massachusetts has no county assessors: each
town assesses itself and MassGIS publishes all of them in one standardized layer, so a stitched
multi-town build is the Massachusetts precedent (run_boston.py). Revisit when the county model
gains a non-Texas pipeline.

Massachusetts assesses at 100% of full and fair cash value (M.G.L. c.59 s.38): every figure here
is full market value.

SOURCE (public, no token; town ids verified live 2026-12-09)
  MassGIS standardized "Level 3" Property Tax Parcels (polygons + assessor records):
  https://services1.arcgis.com/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Property_Tax_Parcels/FeatureServer/0
  Fiscal years differ by town (FY2025-FY2027 as of 2026-12); each parcel ships its own FY.

All the record logic (DOR use-code categories, exemptions 9xx, condo units stacked on their lot,
PROP_IDs split across polygons counted once, condo land estimate) is run_boston.py's, imported.
Differences from run_boston's MassGIS adapter, all found probing these towns:
  1. LOT_UNITS is NOT always acres: Lawrence and Newburyport report square feet ("Sq. Ft.").
     run_boston assumed acres (true for its three towns). Converted per record here.
  2. Footprint keys are prefixed with the numeric TOWN_ID, not the town's first letter
     (Lowell / Lawrence would collide).
  3. FY is not pinned per town (23 towns roll over at different times): it is logged, and the
     build fails only on a roll older than MIN_FY.

Outputs:
- data/jurisidictions/data/merrimackvalley/merrimackvalley-ma-parcels.parquet
- viz/public/merrimackvalley-jurisdiction-overlay.geojson  (town outlines for the region toggle)

Usage:
    python data/jurisidictions/run_merrimackvalley.py               # fetch (cached) + build
    python data/jurisidictions/run_merrimackvalley.py --fetch-only
    python data/jurisidictions/run_merrimackvalley.py --towns 160,149   # quick test (Lowell, Lawrence)
    python data/jurisidictions/run_merrimackvalley.py --no-condo-impute
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_boston as rb  # noqa: E402  (shares the MassGIS fetch, categorizer, roll-up, condo estimate)
from parcel_calculations import (  # noqa: E402
    add_improvement_ratio_fields, classify_property_refined, gis_area_sqft)

ROOT = HERE.parents[1]
DATA_DIR = ROOT / "data" / "jurisidictions" / "data" / "merrimackvalley"
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY = ROOT / "viz" / "public" / "merrimackvalley-jurisdiction-overlay.geojson"
SLUG = "merrimackvalley-ma"

# MassGIS TOWN_ID -> town. Ids are alphabetical over the 351 towns; each verified against the
# layer's CITY field on 2026-12-09.
TOWNS = {
    7: "Amesbury", 9: "Andover", 31: "Billerica", 38: "Boxford", 56: "Chelmsford",
    79: "Dracut", 81: "Dunstable", 105: "Georgetown", 116: "Groveland", 128: "Haverhill",
    149: "Lawrence", 160: "Lowell", 180: "Merrimac", 181: "Methuen", 205: "Newbury",
    206: "Newburyport", 210: "North Andover", 254: "Rowley", 259: "Salisbury",
    295: "Tewksbury", 301: "Tyngsborough", 330: "Westford", 324: "West Newbury",
}
MIN_FY = 2024
# No per-parcel deep link is common to all 23 towns' assessor systems; every parcel links to the
# MassGIS statewide property map, where clicking the parcel shows the assessor record.
LINK = "https://www.mass.gov/info-details/massachusetts-interactive-property-map"

# run_boston's helpers read these module globals.
rb.RAW_DIR = RAW_DIR
rb.MASSGIS_TOWNS = TOWNS
log = rb.log

# MassGIS's statewide layer is heavy: from GitHub's runners the returnCountOnly probe can come
# back as HTTP 200 + {"error": ...} (server timeout / throttling), and run_boston.fetch_geojson
# then crashed formatting count=None (first Actions run, 2026-12-09). Retry the count, log the
# error body, and fall through to an uncounted pull (paging stops on a short page) if it never
# answers. Smaller pages and more retries than run_boston's for the same reason.
import time as _time  # noqa: E402
import requests as _requests  # noqa: E402

_orig_get = _requests.get


def _count_with_retry(url, params=None, **kw):
    last = None
    for attempt in range(6):
        try:
            j = _orig_get(url, params=params, **kw).json()
            if "count" in j:
                return j["count"]
            last = str(j)[:200]
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:160]}"
        log(f"    count retry {attempt + 1}: {last}")
        _time.sleep(10 * (attempt + 1))
    log("    count never answered; pulling without a total")
    return None


def _fetch(query_url, where, out_fields, page=1000, order_by="OBJECTID"):
    total = _count_with_retry(query_url, params={"where": where, "returnCountOnly": "true", "f": "json"},
                              headers=rb.HEADERS, timeout=180)
    log(f"  pulling {total if total is not None else 'unknown'} features where {where!r}")
    pages, off = [], 0
    while True:
        gdf = None
        for attempt in range(8):
            try:
                r = _orig_get(query_url, params={
                    "where": where, "outFields": out_fields, "returnGeometry": "true",
                    "resultOffset": off, "resultRecordCount": page, "outSR": 4326,
                    "orderByFields": order_by, "f": "geojson"}, headers=rb.HEADERS, timeout=300)
                r.raise_for_status()
                # Parse the JSON ourselves: GDAL >= 3.10 (pyogrio 0.13 wheels) rejects ArcGIS's
                # GeoJSON from memory with "URL rejected: No host part in the URL" (its legacy
                # `crs` member), which failed every page of run #3.
                j = r.json()
                if "features" not in j:
                    raise RuntimeError(f"non-GeoJSON body: {r.content[:160]!r}")
                gdf = gpd.GeoDataFrame.from_features(j["features"], crs="EPSG:4326")
                break
            except Exception as e:  # noqa: BLE001
                log(f"    retry {attempt + 1} @off {off}: {type(e).__name__}: {str(e)[:160]}")
                _time.sleep(8 * (attempt + 1))
        if gdf is None:
            raise RuntimeError(f"page failed at offset {off}: {query_url}")
        if not len(gdf):
            break
        pages.append(gdf)
        off += len(gdf)
        if total is not None and off >= total:
            break
        if total is None and len(gdf) < page:
            break
    out = gpd.GeoDataFrame(pd.concat(pages, ignore_index=True), crs="EPSG:4326")
    if total is not None and len(out) != total:
        raise RuntimeError(f"pulled {len(out):,} of {total:,}: truncated pull")
    log(f"  got {len(out):,}")
    return out


rb.fetch_geojson = _fetch


def lot_sqft(size: pd.Series, units: pd.Series) -> pd.Series:
    u = units.fillna("").str.strip().str.upper()
    sq = u.str.contains("SQ") | u.str.contains("SF")
    acres = u.str.startswith("AC") | u.eq("")
    out = pd.Series(np.nan, index=size.index)
    out[acres] = size[acres] * rb.SQFT_PER_ACRE
    out[sq] = size[sq]
    other = ~(sq | acres)
    if other.any():
        log(f"    LOT_UNITS not understood, area from GIS instead: {u[other].value_counts().to_dict()}")
    return out


def town_adapter(town_id: int) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """run_boston.massgis_adapter with per-record lot units, town-id keys and a floor on FY."""
    jur = TOWNS[town_id]
    g = rb.load_massgis_town(town_id)
    cities = g["CITY"].fillna("").str.upper().value_counts()
    if jur.upper() not in set(cities.index[:5]):
        raise SystemExit(f"TOWN_ID {town_id}: expected {jur}, top site cities {cities.head(5).to_dict()}")
    g = g[g["POLY_TYPE"].isin(["FEE", "TAX"])].copy()
    for c in ["LAND_VAL", "BLDG_VAL", "OTHER_VAL", "TOTAL_VAL", "LOT_SIZE"]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    fy = g["FY"].dropna().astype(int).value_counts()
    units = g["LOT_UNITS"].fillna("").value_counts().to_dict()
    log(f"{jur}: {len(g):,} records on {g['LOC_ID'].nunique():,} polygons; FY {fy.to_dict()}; LOT_UNITS {units}")
    if fy.index[0] < MIN_FY:
        raise SystemExit(f"{jur}: MassGIS roll is FY{fy.index[0]} (< FY{MIN_FY}); stale, check the town")
    g["root"] = rb._union_find_footprints(g)
    n_multi = int((g.groupby("root")["LOC_ID"].nunique() > 1).sum())
    log(f"  footprints: {g['root'].nunique():,} ({n_multi} PROP_IDs joined across polygons)")
    # Skill §2: an account repeated across a split parcel's polygons is counted ONCE.
    g["rec_id"] = g["PROP_ID"].fillna("OID" + g["OBJECTID"].astype(str))
    recs = g.sort_values("OBJECTID").drop_duplicates(["root", "rec_id"])
    code = recs["USE_CODE"].fillna("").str.strip()
    sqft = lot_sqft(recs["LOT_SIZE"], recs["LOT_UNITS"])
    addr = recs["SITE_ADDR"].fillna("").str.split("#").str[0].str.strip()
    land, total = recs["LAND_VAL"].fillna(0.0), recs["TOTAL_VAL"].fillna(0.0)
    unsplit = (land <= 0) & (total > 0)
    desc = recs["USE_DESC"].fillna("").str.upper()
    base = code.map(rb.dor_base)
    key = f"{town_id}-"
    rec = pd.DataFrame({
        "jurisdiction": jur,
        "rec_id": recs["rec_id"],
        "fkey": key + recs["root"].astype(str),
        "gis_id": recs["MAP_PAR_ID"].astype(str),
        "land": land,
        "bldg": (total - land).clip(lower=0),
        "total": total,
        "use_code": code,
        "use_desc": recs["USE_DESC"].fillna("").str.strip(),
        "exempt": base.str[:1].eq("9"),
        "is_unit": unsplit & (desc.str.contains("CONDO|CNDO") | base.eq("102")),
        "is_main": ~unsplit & (sqft > 0),
        "condo_marker": desc.str.contains("CONDO|CNDO") | base.eq("102"),
        "stated_sqft": sqft.where(sqft > 0),
        "address": addr,
        "fy": recs["FY"],
    })
    polys = g.drop_duplicates("LOC_ID")[["root", "geometry"]].copy()
    polys["fkey"] = key + polys["root"].astype(str)
    geo = polys.dissolve(by="fkey", as_index=False)[["fkey", "geometry"]]
    return rec, gpd.GeoDataFrame(geo, geometry="geometry", crs="EPSG:4326")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merrimack Valley (MA) parcel ETL from MassGIS L3")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--no-condo-impute", action="store_true")
    ap.add_argument("--towns", help="comma-separated MassGIS TOWN_IDs (default: all 23)")
    args = ap.parse_args()
    ids = [int(t) for t in args.towns.split(",")] if args.towns else list(TOWNS)

    data = {t: town_adapter(t) for t in ids}
    if args.fetch_only:
        return
    stats: dict = {}
    parts = [rb.roll_up(r, g, stats) for r, g in data.values()]
    ex = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    log(f"Combined: {len(ex):,} taxable lots in {len(ids)} towns")

    # Area: assessor lot size when it agrees with the polygon (0.5-2.0x), else the polygon.
    ex["geom_area_sqft"] = ex["geometry"].apply(gis_area_sqft)
    ex.loc[ex["geom_area_sqft"] < 1, "geom_area_sqft"] = np.nan
    rep = pd.to_numeric(ex["stated_sqft"], errors="coerce")
    use_rep = (rep > 0) & (rep / ex["geom_area_sqft"]).between(0.5, 2.0)
    ex["land_area_sqft"] = np.where(use_rep, rep, ex["geom_area_sqft"])
    ex["area_source"] = np.where(use_rep, "assessor", "gis")
    log(f"Area: assessor={int(use_rep.sum()):,} gis={int((~use_rep).sum()):,}")
    ex = ex[ex["land_area_sqft"] > 0].copy()
    ex["likely_remnant"] = (ex["land_area_sqft"] < 500).astype(int)

    ex = rb.impute_condo_land(ex, stats, enabled=not args.no_condo_impute)

    ex["property_land_use_category"] = ex["category"]
    ex["current_full_land_value"] = ex["land"]
    ex["improvement_value"] = ex["bldg"]
    ex["full_market_value"] = ex["total"]
    ex["exemption_flag"] = 0
    refined = classify_property_refined(
        ex, sf_cutoff=0.67, other_cutoff=0.50, exclude_categories=("Other", "Open Space"),
        category_col="property_land_use_category", land_col="current_full_land_value",
        improvement_col="improvement_value", fetch_footprints=False)
    refined[(ex["condo_land_imputed"] == 1) & (refined == "Underdeveloped")] = None
    ex["property_land_use_refined"] = refined
    den = ex["land_area_sqft"]
    ex["land_area_acres"] = den / rb.SQFT_PER_ACRE
    ex["land_value_per_sqft"] = ex["current_full_land_value"] / den
    ex["improvement_value_per_sqft"] = ex["improvement_value"] / den
    ex["full_market_value_per_sqft"] = ex["full_market_value"] / den
    ex = add_improvement_ratio_fields(ex, land_col="current_full_land_value", improvement_col="improvement_value")
    ex["link"] = LINK
    ex["parcel_id"] = ex["gis_id"]
    ex["fiscal_year"] = "FY" + ex["fy"].astype("Int64").astype(str)

    # Smoke alarms (skill §6a) + the singularity view (skill §10): land $/sqft vs neighbours.
    gp = ex.to_crs(rb.MA_EPSG)
    a = gp.geometry.area * 10.7639
    log(f"footprint sqft p1/p5/p10: {[round(a.quantile(q)) for q in (.01, .05, .10)]}")
    log(f"sub-500 / sub-1000 sqft valued: {int(((a < 500) & (ex['full_market_value'] > 0)).sum())} / "
        f"{int(((a < 1000) & (ex['full_market_value'] > 0)).sum())}")
    rp = gp.geometry.representative_point()
    vc = (rp.x.round(1).astype(str) + "," + rp.y.round(1).astype(str)).value_counts()
    log(f"stacked clusters: {int((vc > 1).sum())}; max stack {int(vc.max())}")
    holes = ex.geometry.apply(lambda g: sum(len(p.interiors) for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])))
    log(f"parcels with holes: {int((holes > 0).sum())}")
    from scipy.spatial import cKDTree
    xy = np.column_stack([rp.x.to_numpy(), rp.y.to_numpy()])
    lv = ex["land_value_per_sqft"].to_numpy()
    nb = cKDTree(xy).query_ball_point(xy, r=300)
    med = np.array([np.nanmedian(lv[i]) for i in nb])
    sing = (lv >= 4 * med) & (lv >= np.nanquantile(lv, 0.9)) & (ex["likely_remnant"].to_numpy() == 0)
    sc = ex.loc[sing, ["jurisdiction", "parcel_id", "address", "use_desc", "land_area_acres",
                       "current_full_land_value", "land_value_per_sqft"]].copy()
    sc["neighbourhood_median_psf"] = med[sing]
    sc.sort_values("land_value_per_sqft", ascending=False).to_csv(DATA_DIR / f"{SLUG}-singularities.csv", index=False)
    log(f"singularities (>=4x 300 m median, top 10%): {int(sing.sum()):,} -> {SLUG}-singularities.csv")

    COLUMNS = ["geometry", "jurisdiction", "parcel_id", "address", "fiscal_year", "use_code", "use_desc",
               "exemption_flag", "property_land_use_category", "property_land_use_refined",
               "full_market_value", "full_market_value_per_sqft", "current_full_land_value",
               "land_value_per_sqft", "improvement_value", "improvement_value_per_sqft",
               "assessor_land_value", "condo_land_imputed", "n_accounts", "n_condo_units",
               "TLLDIMPROV", "IMPR_LAND_RATIO", "IMPR_LAND_PCT", "IMPR_PCT_TOTAL",
               "link", "land_area_acres", "area_source", "likely_remnant"]
    final = gpd.GeoDataFrame(ex[COLUMNS].reset_index(drop=True), geometry="geometry", crs="EPSG:4326")
    for c in ["n_accounts", "n_condo_units", "condo_land_imputed", "likely_remnant", "exemption_flag"]:
        final[c] = final[c].astype("int32")
    out = DATA_DIR / f"{SLUG}-parcels.parquet"
    final.to_parquet(out, index=False)
    log(f"SAVED {out} | rows {len(final):,}")

    towns = gpd.GeoDataFrame(pd.concat([g for _, g in data.values()]), crs="EPSG:4326")
    towns["name"] = towns["fkey"].str.split("-").str[0].astype(int).map(TOWNS)
    diss = towns[["name", "geometry"]].dissolve(by="name").reset_index()
    diss["geometry"] = diss.geometry.buffer(0.00002).buffer(-0.00002).simplify(0.00015)
    OVERLAY.parent.mkdir(parents=True, exist_ok=True)
    diss.to_file(OVERLAY, driver="GeoJSON")
    log(f"SAVED {OVERLAY.relative_to(ROOT)} ({len(diss)} towns)")

    log("category: " + str(final["property_land_use_category"].value_counts().to_dict()))
    log("refined: " + str(final["property_land_use_refined"].value_counts(dropna=False).to_dict()))
    print("\n=== PER-TOWN SUMMARY ===")
    rows = []
    for jur, d in final.groupby("jurisdiction"):
        s = stats[jur]
        rows.append({
            "town": jur, "fy": d["fiscal_year"].max(), "lots": len(d),
            "land_$M": round(d["current_full_land_value"].sum() / 1e6, 1),
            "condo_est_$M": round((d["current_full_land_value"] - d["assessor_land_value"]).sum() / 1e6, 1),
            "total_$M": round(d["full_market_value"].sum() / 1e6, 1),
            "acres": round(d["land_area_acres"].sum()),
            "land_psf_p50": round(d["land_value_per_sqft"].median(), 2),
            "exempt_land_$M": round(s["exempt_land"] / 1e6, 1),
            "unmapped_lots": s["unmapped_lots"], "unmapped_$M": round(s["unmapped_total"] / 1e6, 1),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(DATA_DIR / f"{SLUG}-town-summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"TOTAL: {len(final):,} lots, land ${final['current_full_land_value'].sum() / 1e9:,.2f}B, "
          f"market ${final['full_market_value'].sum() / 1e9:,.2f}B")


if __name__ == "__main__":
    main()
