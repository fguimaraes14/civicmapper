#!/usr/bin/env python3
"""
SHINE land-lead details for the Merrimack Valley build (fork-only).

For every lead in the SHINE lead list (vacant land the assessor rates developable or potentially
developable, codes 130/131/390/391/440/441, 0.2-500 acres, not a remnant, land >= $1,000), adds:

  Owner of record    MassGIS L3: OWNER1, OWN_CO, mailing address, owner type, absentee flag
  Last sale          LS_DATE, LS_PRICE, deed book/page (LS_BOOK/LS_PAGE), years held
  Zoning             the town's own zoning code as the assessor records it (ZONING)
  Wetlands           MassDEP Wetlands (1:12,000): % of the lot mapped wetland, % within 100 ft
                     of a mapped wetland (the WPA buffer zone; includes the wetland), wetland types
  Flood              FEMA NFHL (MassGIS copy): % of the lot in the 1%-annual-chance flood zone
                     (SFHA), and the flood zones the lot touches

Writes shine-exports/mv-lead-details.csv keyed by town + parcel_id + address.

Sources (downloaded once per run, cached by the workflow):
  https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/shapefiles/state/wetlandsdep.zip
  https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/shapefiles/state/nfhl.zip
  MassGIS L3 per-town file geodatabases, assessor table M###Assess (owner/sale/zoning)

Usage: python data/jurisidictions/enrich_shine_leads.py --out shine-exports
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
SRC = ROOT / "data/jurisidictions/data/merrimackvalley/merrimackvalley-ma-parcels.parquet"
CACHE = ROOT / "data/jurisidictions/data/merrimackvalley/overlays"
MA_EPSG = 26986
BUFFER_M = 100 * 0.3048
DOWNLOADS = {
    "wetlands": "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/shapefiles/state/wetlandsdep.zip",
    "flood": "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/shapefiles/state/nfhl.zip",
}
LEAD_CODES = {"130", "131", "390", "391", "440", "441"}
TOWN_IDS = {
    "Amesbury": 7, "Andover": 9, "Billerica": 31, "Boxford": 38, "Chelmsford": 56, "Dracut": 79,
    "Dunstable": 81, "Georgetown": 105, "Groveland": 116, "Haverhill": 128, "Lawrence": 149,
    "Lowell": 160, "Merrimac": 180, "Methuen": 181, "Newbury": 205, "Newburyport": 206,
    "North Andover": 210, "Rowley": 254, "Salisbury": 259, "Tewksbury": 295, "Tyngsborough": 301,
    "Westford": 330, "West Newbury": 324,
}
HEADERS = {"User-Agent": "civicmapper-fork/shine-enrich"}


def log(m: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {m}", flush=True)


def leads() -> gpd.GeoDataFrame:
    g = gpd.read_parquet(SRC)
    base = g["use_code"].astype(str).str.strip().str[:3]
    acres = g["land_area_acres"]
    keep = ((g["property_land_use_refined"] == "Vacant") & base.isin(LEAD_CODES)
            & (g["likely_remnant"] == 0) & (acres >= 0.2) & (acres <= 500)
            & (g["current_full_land_value"] >= 1000))
    out = g.loc[keep, ["jurisdiction", "parcel_id", "address", "geometry"]].copy()
    out["address"] = out["address"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    out["parcel_id"] = out["parcel_id"].fillna("")
    log(f"leads: {len(out):,}")
    return out.rename(columns={"jurisdiction": "town"}).reset_index(drop=True)


# ---------------------------------------------------------------- owners / sales / zoning
# Exact use codes seen on lead lots (3- and 4-character forms). An IN list on exact values;
# the first Actions run's USE_CODE LIKE '13%' queries timed out server-side from Dracut on.
LEAD_USE_CODES = ["130", "1300", "130V", "131", "1310", "390", "3900", "390V", "391", "3910",
                  "440", "4400", "440V", "441", "4410"]


# MassGIS's download-links table lists http://download.massgis.digital.mass.gov/...; the same
# bucket answers path-style over https (as the wetlands/flood zips do). Tried in this order.
GDB_URLS = ["https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/gdbs/l3parcels/M{tid:03d}_parcels_gdb.zip",
            "http://download.massgis.digital.mass.gov/gdbs/l3parcels/M{tid:03d}_parcels_gdb.zip"]


def owner_records() -> pd.DataFrame:
    """Owner / sale / zoning from each town's MassGIS L3 file geodatabase (static download, listed
    in MassGIS's parcel-download links table), assessor table M###Assess. The live FeatureServer
    answered 504s and 400s under load from GitHub's runners (runs #8, #10, #11)."""
    import pyogrio
    keep = set(LEAD_USE_CODES)
    want = ["MAP_PAR_ID", "USE_CODE", "LAND_VAL", "OWNER1", "OWN_CO", "OWN_ADDR", "OWN_CITY",
            "OWN_STATE", "OWN_ZIP", "LS_DATE", "LS_PRICE", "LS_BOOK", "LS_PAGE", "ZONING"]
    gdir = CACHE / "l3gdb"
    gdir.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for town, tid in TOWN_IDS.items():
        try:
            z = gdir / f"M{tid:03d}_parcels_gdb.zip"
            if not z.exists():
                last = None
                for attempt in range(4):
                    url = GDB_URLS[attempt % len(GDB_URLS)].format(tid=tid)
                    try:
                        with requests.get(url, headers=HEADERS, stream=True, timeout=300) as r:
                            r.raise_for_status()
                            with open(z, "wb") as f:
                                for chunk in r.iter_content(1 << 20):
                                    f.write(chunk)
                        break
                    except Exception as e:  # noqa: BLE001
                        last = f"{url}: {type(e).__name__}: {str(e)[:120]}"
                        z.unlink(missing_ok=True)
                        time.sleep(10 * (attempt + 1))
                else:
                    raise RuntimeError(f"download failed: {last}")
            d = gdir / f"M{tid:03d}"
            if not d.exists():
                zipfile.ZipFile(z).extractall(d)
            gdb = next(p for p in d.rglob("*.gdb") if p.is_dir())
            layers = [str(n) for n, _ in pyogrio.list_layers(gdb)]
            lay = next(n for n in layers if n.upper().endswith("ASSESS"))
            a = pyogrio.read_dataframe(gdb, layer=lay, read_geometry=False)
            a.columns = [c.upper() for c in a.columns]
            a = a[a["USE_CODE"].astype(str).str.strip().isin(keep)].copy()
            if "MAP_PAR_ID" not in a.columns:
                # The assessor table keys parcels by LOC_ID; MAP_PAR_ID is on the TaxPar polygons.
                tlay = next(n for n in layers if n.upper().endswith("TAXPAR"))
                tp = pyogrio.read_dataframe(gdb, layer=tlay, columns=["MAP_PAR_ID", "LOC_ID"],
                                            read_geometry=False)
                tp.columns = [c.upper() for c in tp.columns]
                a = a.merge(tp.drop_duplicates("LOC_ID"), on="LOC_ID", how="left")
            cols = [c for c in want if c in a.columns]
            a = a[cols]
            a["town"] = town
            rows.append(a)
            log(f"  {town}: {lay} -> {len(a):,} lead-code records")
        except Exception as e:  # noqa: BLE001
            missing.append(town)
            log(f"  {town}: owner lookup FAILED ({type(e).__name__}: {str(e)[:160]}); owner columns stay blank")
    if missing:
        log(f"owner data missing for: {', '.join(missing)}")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=want + ["town"])


def owner_type(name: str) -> str:
    n = f" {name.upper()} "
    if re.search(r"\b(TOWN|CITY) OF\b|COMMONWEALTH|\bMASS(ACHUSETTS)?\b.*\b(DEPT|DEPARTMENT|DCR|HIGHWAY)\b|"
                 r"HOUSING AUTHORITY|REDEVELOPMENT|SCHOOL DIST|\bUNITED STATES\b|\bUSA\b", n):
        return "Government"
    if re.search(r"CONSERVATION|LAND TRUST|AUDUBON|TRUSTEES OF RESERVATIONS|ESSEX COUNTY GREENBELT|"
                 r"\bOPEN SPACE\b", n):
        return "Conservation"
    if re.search(r"CHURCH|PARISH|DIOCESE|ARCHBISHOP|TEMPLE|CONGREGATION|CEMETERY", n):
        return "Religious / cemetery"
    if re.search(r"\bASSOC(IATION)?\b|\bCONDO(MINIUM)?\b|\bHOA\b|HOMEOWNERS", n):
        return "Association"
    if re.search(r"\b(TRUST|TRST|TR|TRS)\b|NOMINEE", n) and not re.search(
            r"\b(LLC|L L C|INC|CORP|CORPORATION|LTD|LP|LLP)\b", n):
        return "Trust"  # MA realty / nominee trusts
    if re.search(r"\b(LLC|L L C|INC|CORP|CORPORATION|CO|COMPANY|LTD|LP|LLP|REALTY|PROPERTIES|"
                 r"DEVELOPMENT|DEVELOPERS|BUILDERS|HOMES|CONSTRUCTION|HOLDINGS|PARTNERS|ENTERPRISES|"
                 r"INVESTMENTS?|GROUP|VENTURES)\b", n):
        return "Company"
    if re.search(r"\bTRUST\b|\bTRUSTEE|\bTR\b|\bTRS\b|NOMINEE|REALTY TR", n):
        return "Trust"
    if re.search(r"\bESTATE OF\b|\bEST OF\b|\bHEIRS\b", n):
        return "Estate"
    return "Individual" if n.strip() else ""


def attach_owners(L: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    rec = rec.copy()
    rec["MAP_PAR_ID"] = rec["MAP_PAR_ID"].fillna("").astype(str)
    rec["LAND_VAL"] = pd.to_numeric(rec["LAND_VAL"], errors="coerce").fillna(0)
    rec = (rec.sort_values("LAND_VAL", ascending=False)
              .drop_duplicates(["town", "MAP_PAR_ID"]))
    m = L.merge(rec, how="left", left_on=["town", "parcel_id"], right_on=["town", "MAP_PAR_ID"])
    log(f"owner match: {m['OWNER1'].notna().sum():,} of {len(m):,}")
    owner = m["OWNER1"].fillna("").str.strip()
    co = m["OWN_CO"].fillna("").str.strip()
    co = co.where(~co.str.upper().isin(["US", "USA", "UNITED STATES"]), "")  # a country, not a co-owner
    m["Owner"] = np.where(co != "", owner + " / " + co, owner)
    m["Owner type"] = m["OWNER1"].fillna("").map(owner_type)
    m["Owner mailing address"] = (m["OWN_ADDR"].fillna("").str.strip() + ", " + m["OWN_CITY"].fillna("").str.strip()
                                  + " " + m["OWN_STATE"].fillna("").str.strip() + " "
                                  + m["OWN_ZIP"].fillna("").astype(str).str.strip()).str.strip(" ,")
    state = m["OWN_STATE"].fillna("").str.strip().str.upper()
    city = m["OWN_CITY"].fillna("").str.strip().str.upper()
    m["Owner location"] = np.select(
        [m["OWNER1"].isna(), (state != "") & (state != "MA"), city.eq(m["town"].str.upper()) | city.eq("")],
        ["", "Out of state", "Same town"], "Elsewhere in MA")
    d = pd.to_datetime(m["LS_DATE"].fillna("").astype(str).str[:8], format="%Y%m%d", errors="coerce")
    m["Last sale date"] = d.dt.strftime("%Y-%m-%d")
    m["Years since sale"] = ((pd.Timestamp.now() - d).dt.days / 365.25).round(1)
    m["Last sale price"] = pd.to_numeric(m["LS_PRICE"], errors="coerce")
    bk, pg = m["LS_BOOK"].fillna("").astype(str).str.strip(), m["LS_PAGE"].fillna("").astype(str).str.strip()
    m["Deed book/page"] = np.where((bk != "") & (pg != ""), bk + "/" + pg, "")
    m["Zoning (town code)"] = m["ZONING"].fillna("").str.strip()
    return m


# ---------------------------------------------------------------- wetlands / flood
def overlay(kind: str, need_cols: set[str], bbox_ma) -> gpd.GeoDataFrame:
    """Download (cached) a MassGIS statewide shapefile zip; read the layer that has need_cols,
    clipped to bbox_ma (EPSG:26986 coords), returned in EPSG:26986."""
    CACHE.mkdir(parents=True, exist_ok=True)
    z = CACHE / f"{kind}.zip"
    if not z.exists():
        log(f"downloading {kind} ...")
        with requests.get(DOWNLOADS[kind], headers=HEADERS, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(z, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    d = CACHE / kind
    if not d.exists():
        zipfile.ZipFile(z).extractall(d)
    for shp in sorted(d.rglob("*.shp")):
        probe = gpd.read_file(shp, rows=1)
        if need_cols <= set(probe.columns):
            bb = gpd.GeoSeries.from_xy([bbox_ma[0], bbox_ma[2]], [bbox_ma[1], bbox_ma[3]],
                                       crs=MA_EPSG).to_crs(probe.crs).total_bounds
            g = gpd.read_file(shp, bbox=tuple(bb))
            log(f"{kind}: {shp.name} -> {len(g):,} polygons in the study area (crs {g.crs})")
            return g.to_crs(MA_EPSG)
    raise RuntimeError(f"no shapefile in {kind}.zip has columns {need_cols}")


def overlap_stats(L: gpd.GeoDataFrame) -> pd.DataFrame:
    lots = L.to_crs(MA_EPSG)
    lots["geometry"] = lots.geometry.buffer(0)
    area = lots.geometry.area.to_numpy()
    xmin, ymin, xmax, ymax = lots.total_bounds
    pad = 200
    bbox_ma = (xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    out = pd.DataFrame(index=lots.index)

    # wetlands
    wet = overlay("wetlands", {"IT_VALDESC"}, bbox_ma)
    wet = wet[wet["IT_VALDESC"].fillna("").str.upper() != ""].copy()
    wet["geometry"] = wet.geometry.buffer(0)
    tree = STRtree(wet.geometry.values)
    buf_tree_geoms = wet.geometry.buffer(BUFFER_M).values
    buf_tree = STRtree(buf_tree_geoms)
    pct_w, pct_b, types = [], [], []
    for i, geom in enumerate(lots.geometry.values):
        hit = tree.query(geom, predicate="intersects")
        if len(hit):
            inter = geom.intersection(gpd.GeoSeries(wet.geometry.values[hit]).union_all())
            pct_w.append(inter.area / area[i] * 100 if area[i] else np.nan)
            t = wet["IT_VALDESC"].values[hit]
            types.append(", ".join(pd.Series(t).str.title().value_counts().index[:3]))
        else:
            pct_w.append(0.0)
            types.append("")
        bh = buf_tree.query(geom, predicate="intersects")
        if len(bh):
            inter = geom.intersection(gpd.GeoSeries(buf_tree_geoms[bh]).union_all())
            pct_b.append(inter.area / area[i] * 100 if area[i] else np.nan)
        else:
            pct_b.append(0.0)
    out["% mapped wetland"] = np.round(pct_w, 1)
    out["% within 100 ft of wetland"] = np.round(pct_b, 1)
    out["Wetland types"] = types
    log("wetlands overlap done")

    # flood
    fl = overlay("flood", {"FLD_ZONE", "SFHA_TF"}, bbox_ma).copy()
    fl["geometry"] = fl.geometry.buffer(0)
    sfha = fl[fl["SFHA_TF"].astype(str).str.upper().isin(["T", "TRUE", "Y"])]
    ftree, stree = STRtree(fl.geometry.values), STRtree(sfha.geometry.values)
    pct_f, zones = [], []
    for i, geom in enumerate(lots.geometry.values):
        hit = stree.query(geom, predicate="intersects")
        if len(hit):
            inter = geom.intersection(gpd.GeoSeries(sfha.geometry.values[hit]).union_all())
            pct_f.append(inter.area / area[i] * 100 if area[i] else np.nan)
        else:
            pct_f.append(0.0)
        zh = ftree.query(geom, predicate="intersects")
        z = sorted({str(v) for v in fl["FLD_ZONE"].values[zh] if str(v) not in ("", "None", "nan")})
        zones.append(", ".join(z))
    out["% in 100-yr flood zone"] = np.round(pct_f, 1)
    out["FEMA flood zones"] = zones
    log("flood overlap done")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "shine-exports"))
    out_dir = Path(ap.parse_args().out)
    out_dir.mkdir(parents=True, exist_ok=True)

    L = leads()
    m = attach_owners(L.drop(columns="geometry"), owner_records())
    ov = overlap_stats(L)
    res = pd.concat([m[["town", "parcel_id", "address", "Owner", "Owner type", "Owner location",
                        "Owner mailing address", "Last sale date", "Years since sale", "Last sale price",
                        "Deed book/page", "Zoning (town code)"]].reset_index(drop=True),
                     ov.reset_index(drop=True)], axis=1)
    res.to_csv(out_dir / "mv-lead-details.csv", index=False)
    log(f"wrote {len(res):,} rows -> {out_dir / 'mv-lead-details.csv'}")
    for c in ["Owner type", "Owner location"]:
        log(f"{c}: {res[c].value_counts().to_dict()}")
    log(f"lots with any mapped wetland: {(res['% mapped wetland'] > 0).sum():,}; "
        f"any SFHA: {(res['% in 100-yr flood zone'] > 0).sum():,}; "
        f"zoning blank: {(res['Zoning (town code)'] == '').sum():,}")


if __name__ == "__main__":
    main()
