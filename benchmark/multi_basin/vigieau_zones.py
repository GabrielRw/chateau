"""Fetch and simplify official French VigiEau active surface water alert zone polygons.

Uses only the standard library and requests (zero shapely dependency).
Writes a compact gzipped GeoJSON FeatureCollection for PyDeck GeoJsonLayer overlay.

Usage:
  .venv/bin/python -u -m benchmark.multi_basin.vigieau_zones
"""

from __future__ import annotations

import gzip
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

VIGIEAU_GEOJSON_URL = (
    "https://regleau.s3.gra.perf.cloud.ovh.net/geojson/zones_arretes_en_vigueur.geojson"
)
DATAGOUV_DATASET_URL = (
    "https://www.data.gouv.fr/api/1/datasets/donnee-secheresse-vigieau/"
)
DEFAULT_ZONES_PATH = (
    Path(__file__).resolve().parent / "results" / "vigieau_zones_latest.geojson.gz"
)

ZONE_LABELS: dict[str, str] = {
    "vigilance": "Vigilance",
    "alerte": "Alerte",
    "alerte_renforcee": "Alerte Renforcée",
    "crise": "Crise",
}

ZONE_FILL_RGBA: dict[str, list[int]] = {
    "vigilance": [199, 201, 204, 105],
    "alerte": [255, 240, 0, 105],
    "alerte_renforcee": [255, 165, 0, 115],
    "crise": [255, 0, 0, 120],
}

ZONE_LINE_RGBA: dict[str, list[int]] = {
    "vigilance": [100, 116, 139, 175],
    "alerte": [180, 150, 0, 200],
    "alerte_renforcee": [194, 90, 0, 210],
    "crise": [185, 28, 28, 220],
}

METRO_LON_RANGE = (-6.0, 10.5)
METRO_LAT_RANGE = (41.0, 52.0)


def _point_line_distance(
    pt: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    x, y = pt
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    denom = dx * dx + dy * dy
    if denom <= 1e-18:
        return math.hypot(x - x1, y - y1)
    t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / denom))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(x - proj_x, y - proj_y)


def _simplify_ring(
    ring: list[Any],
    tolerance: float = 0.012,
    *,
    decimals: int = 3,
) -> list[list[float]] | None:
    """Iterative Douglas-Peucker simplification for a closed GeoJSON linear ring."""
    if not ring or len(ring) < 4:
        return None
    pts: list[tuple[float, float]] = [
        (float(c[0]), float(c[1])) for c in ring if isinstance(c, (list, tuple)) and len(c) >= 2
    ]
    if len(pts) < 4:
        return None

    # Drop closing duplicate during simplification, then restore it cleanly.
    if pts[0] == pts[-1]:
        open_pts = pts[:-1]
    else:
        open_pts = pts
    n = len(open_pts)
    if n < 3:
        return None

    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        max_dist = -1.0
        max_idx = -1
        p_lo = open_pts[lo]
        p_hi = open_pts[hi]
        for idx in range(lo + 1, hi):
            dist = _point_line_distance(open_pts[idx], p_lo, p_hi)
            if dist > max_dist:
                max_dist = dist
                max_idx = idx
        if max_dist > tolerance and max_idx > lo:
            keep[max_idx] = True
            stack.append((lo, max_idx))
            stack.append((max_idx, hi))

    out: list[list[float]] = []
    for flag, (x, y) in zip(keep, open_pts):
        if not flag:
            continue
        rx = round(x, decimals)
        ry = round(y, decimals)
        if not out or out[-1][0] != rx or out[-1][1] != ry:
            out.append([rx, ry])

    if len(out) < 3:
        return None
    if out[0] != out[-1]:
        out.append([out[0][0], out[0][1]])
    if len(out) < 4:
        return None
    return out


def _geometry_in_metro_france(geom: dict[str, Any]) -> bool:
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    lons: list[float] = []
    lats: list[float] = []

    def _collect(poly_coords: Any) -> None:
        if not poly_coords:
            return
        outer = poly_coords[0]
        step = max(1, len(outer) // 24)
        for c in outer[::step]:
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                lons.append(float(c[0]))
                lats.append(float(c[1]))

    if gtype == "Polygon":
        _collect(coords)
    elif gtype == "MultiPolygon":
        for poly in coords:
            _collect(poly)
    else:
        return False

    if not lons or not lats:
        return False
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    return not (
        max_lon < METRO_LON_RANGE[0]
        or min_lon > METRO_LON_RANGE[1]
        or max_lat < METRO_LAT_RANGE[0]
        or min_lat > METRO_LAT_RANGE[1]
    )


def _simplify_polygon(poly: list[Any], tolerance: float, decimals: int) -> list[list[list[float]]] | None:
    if not poly:
        return None
    outer = _simplify_ring(poly[0], tolerance=tolerance, decimals=decimals)
    if outer is None:
        return None
    rings = [outer]
    for hole in poly[1:]:
        shole = _simplify_ring(hole, tolerance=tolerance, decimals=decimals)
        if shole is not None:
            rings.append(shole)
    return rings


def simplify_vigieau_geojson(
    raw_fc: dict[str, Any],
    *,
    water_type: str = "SUP",
    tolerance: float = 0.012,
    decimals: int = 3,
) -> dict[str, Any]:
    """Filter raw VigiEau FeatureCollection to active metro France SUP zones and simplify."""
    out_features: list[dict[str, Any]] = []
    for feat in raw_fc.get("features") or []:
        if not isinstance(feat, dict):
            continue
        props = feat.get("properties") or {}
        if str(props.get("type") or "").upper() != water_type.upper():
            continue
        niveau = str(props.get("niveauGravite") or "").lower().strip()
        if niveau not in ZONE_FILL_RGBA:
            continue
        geom = feat.get("geometry") or {}
        if not _geometry_in_metro_france(geom):
            continue

        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        new_geom: dict[str, Any] | None = None
        if gtype == "Polygon":
            sp = _simplify_polygon(coords, tolerance=tolerance, decimals=decimals)
            if sp is not None:
                new_geom = {"type": "Polygon", "coordinates": sp}
        elif gtype == "MultiPolygon":
            polys: list[list[list[list[float]]]] = []
            for poly in coords:
                sp = _simplify_polygon(poly, tolerance=tolerance, decimals=decimals)
                if sp is not None:
                    polys.append(sp)
            if polys:
                new_geom = {"type": "MultiPolygon", "coordinates": polys}
        if new_geom is None:
            continue

        dept = props.get("departement")
        dept_name = dept.get("nom", "") if isinstance(dept, dict) else str(dept or "")
        out_features.append(
            {
                "type": "Feature",
                "geometry": new_geom,
                "properties": {
                    "nom": str(props.get("nom") or "").strip(),
                    "departement": str(dept_name).strip(),
                    "niveau": niveau,
                    "level": ZONE_LABELS[niveau],
                    "fill_color": ZONE_FILL_RGBA[niveau],
                    "line_color": ZONE_LINE_RGBA[niveau],
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "water_type": water_type.upper(),
        "features": out_features,
    }


def _discover_geojson_url() -> str:
    try:
        ds = requests.get(DATAGOUV_DATASET_URL, timeout=20).json()
        for res in ds.get("resources") or []:
            title = str(res.get("title") or "").lower()
            fmt = str(res.get("format") or "").lower()
            url = str(res.get("url") or "")
            if fmt == "geojson" and "vigueur" in title and url.startswith("http"):
                return url
    except Exception:
        pass
    return VIGIEAU_GEOJSON_URL


def fetch_and_save_vigieau_zones(
    output_path: Path = DEFAULT_ZONES_PATH,
    *,
    tolerance: float = 0.012,
    decimals: int = 3,
) -> dict[str, Any]:
    """Download the official VigiEau active zones GeoJSON, simplify, and write gzipped JSON."""
    t0 = time.perf_counter()
    url = VIGIEAU_GEOJSON_URL
    resp = requests.get(url, timeout=120)
    if resp.status_code != 200:
        url = _discover_geojson_url()
        resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    raw_bytes = len(resp.content)
    raw_fc = resp.json()
    simplified = simplify_vigieau_geojson(raw_fc, tolerance=tolerance, decimals=decimals)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as fh:
        json.dump(simplified, fh, separators=(",", ":"))

    size_kb = output_path.stat().st_size / 1024.0
    print(
        f"Wrote {output_path} ({size_kb:.1f} KB gzipped from {raw_bytes / 1e6:.1f} MB raw) | "
        f"features={len(simplified['features'])} in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return simplified


def main() -> None:
    fetch_and_save_vigieau_zones()


if __name__ == "__main__":
    main()
