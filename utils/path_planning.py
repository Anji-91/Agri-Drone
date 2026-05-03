# utils/path_planning.py — Drone prescription-map & flight-path generator

"""
Given a segmentation mask, this module:
  1. Identifies and ranks stressed crop zones (blobs)
  2. Generates a coverage waypoint path (boustrophedon / lawnmower pattern)
  3. Computes estimated flight metrics (distance, time, coverage %)
  4. Exports the path as JSON (UI-ready) and optionally as KML

All coordinates are in pixel space by default.
Supply pixel_resolution_m and an (origin_lat, origin_lon) to get GPS coords.
"""

import numpy as np
import json, os
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Optional
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (PIXEL_RESOLUTION_M, MIN_STRESSED_PATCH_PX,
                    COVERAGE_WIDTH_M, DRONE_SPEED_MS, DRONE_ALTITUDE_M)


# ── Data structures ──────────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    row_min: int
    row_max: int
    col_min: int
    col_max: int

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.row_min + self.row_max) / 2,
                (self.col_min + self.col_max) / 2)

    @property
    def area_px(self) -> int:
        return (self.row_max - self.row_min) * (self.col_max - self.col_min)


@dataclass
class StressedZone:
    zone_id:        int
    bbox:           BoundingBox
    pixel_count:    int
    severity_score: float       # 0–1; 1 = most severe / largest
    centroid_px:    Tuple[float, float]
    centroid_gps:   Optional[Tuple[float, float]] = None


@dataclass
class Waypoint:
    idx:         int
    row_px:      float
    col_px:      float
    action:      str             # "fly", "spray", "hover"
    altitude_m:  float = DRONE_ALTITUDE_M
    lat:         Optional[float] = None
    lon:         Optional[float] = None


@dataclass
class FlightPlan:
    total_waypoints:     int
    total_distance_m:    float
    estimated_time_s:    float
    stressed_area_m2:    float
    stressed_area_pct:   float
    coverage_efficiency: float   # % of stressed area actually covered
    waypoints:           List[Waypoint] = field(default_factory=list)
    zones:               List[StressedZone] = field(default_factory=list)


# ── Zone detection ────────────────────────────────────────────────────────────────

def detect_stressed_zones(mask: np.ndarray,
                          min_size_px: int = MIN_STRESSED_PATCH_PX
                          ) -> List[StressedZone]:
    """
    Find connected blobs of stressed pixels (class 2) using simple connected-
    component analysis (scipy) or manual BFS fallback.

    Parameters
    ----------
    mask        : (H, W) int array with values 0/1/2
    min_size_px : ignore blobs smaller than this (noise filter)

    Returns
    -------
    List of StressedZone, sorted by size descending.
    """
    stressed_binary = (mask == 2).astype(np.uint8)
    total_crop_px   = np.sum(mask >= 1)

    try:
        from scipy.ndimage import label as sci_label
        labeled, n_labels = sci_label(stressed_binary)
    except ImportError:
        labeled, n_labels = _bfs_label(stressed_binary)

    zones = []
    for zone_id in range(1, n_labels + 1):
        blob = (labeled == zone_id)
        px_count = int(blob.sum())
        if px_count < min_size_px:
            continue

        rows, cols = np.where(blob)
        bbox = BoundingBox(
            row_min=int(rows.min()), row_max=int(rows.max()),
            col_min=int(cols.min()), col_max=int(cols.max()),
        )
        centroid = (float(rows.mean()), float(cols.mean()))
        severity = px_count / max(total_crop_px, 1)

        zones.append(StressedZone(
            zone_id=zone_id,
            bbox=bbox,
            pixel_count=px_count,
            severity_score=round(severity, 4),
            centroid_px=centroid,
        ))

    zones.sort(key=lambda z: z.pixel_count, reverse=True)
    # Normalise severity to [0, 1] relative to largest zone
    if zones:
        max_sz = zones[0].pixel_count
        for z in zones:
            z.severity_score = round(z.pixel_count / max_sz, 4)

    return zones


def _bfs_label(binary: np.ndarray) -> Tuple[np.ndarray, int]:
    """Minimal BFS connected-component labelling (fallback without scipy)."""
    from collections import deque
    H, W     = binary.shape
    labeled  = np.zeros_like(binary, dtype=np.int32)
    label_id = 0
    for r in range(H):
        for c in range(W):
            if binary[r, c] == 1 and labeled[r, c] == 0:
                label_id += 1
                q = deque([(r, c)])
                while q:
                    cr, cc = q.popleft()
                    if cr < 0 or cr >= H or cc < 0 or cc >= W:
                        continue
                    if labeled[cr, cc] != 0 or binary[cr, cc] == 0:
                        continue
                    labeled[cr, cc] = label_id
                    q.extend([(cr-1,cc),(cr+1,cc),(cr,cc-1),(cr,cc+1)])
    return labeled, label_id


# ── Waypoint generation ───────────────────────────────────────────────────────────

def generate_lawnmower_path(zone: StressedZone,
                             pixel_res_m: float = PIXEL_RESOLUTION_M,
                             coverage_width_m: float = COVERAGE_WIDTH_M,
                             ) -> List[Waypoint]:
    """
    Boustrophedon (lawnmower) coverage path over a bounding box.
    Rows are spaced by the drone's spray swath width.
    """
    swath_px = max(1, int(coverage_width_m / pixel_res_m))
    waypoints = []
    idx = 0
    left_to_right = True

    for row in range(zone.bbox.row_min, zone.bbox.row_max + 1, swath_px):
        c_start = zone.bbox.col_min if left_to_right else zone.bbox.col_max
        c_end   = zone.bbox.col_max if left_to_right else zone.bbox.col_min
        waypoints.append(Waypoint(idx=idx, row_px=float(row),
                                  col_px=float(c_start), action="fly"))
        idx += 1
        waypoints.append(Waypoint(idx=idx, row_px=float(row),
                                  col_px=float(c_end),   action="spray"))
        idx += 1
        left_to_right = not left_to_right

    return waypoints


def generate_full_flight_plan(mask: np.ndarray,
                               pixel_res_m: float = PIXEL_RESOLUTION_M,
                               coverage_width_m: float = COVERAGE_WIDTH_M,
                               drone_speed: float = DRONE_SPEED_MS,
                               origin_gps: Optional[Tuple[float,float]] = None
                               ) -> FlightPlan:
    """
    Full pipeline: mask → stressed zones → ordered waypoints → FlightPlan.

    Parameters
    ----------
    mask            : (H, W) segmentation mask (0/1/2)
    pixel_res_m     : metres per pixel
    coverage_width_m: spray swath width in metres
    drone_speed     : drone cruise speed m/s
    origin_gps      : (lat, lon) of top-left pixel (for GPS export)

    Returns
    -------
    FlightPlan dataclass (serialisable to JSON)
    """
    zones = detect_stressed_zones(mask)
    if not zones:
        return FlightPlan(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    all_waypoints: List[Waypoint] = []

    # Visit zones largest → smallest (greedy priority)
    for zone in zones:
        if origin_gps:
            lat, lon = pixel_to_gps(*zone.centroid_px, origin_gps, pixel_res_m)
            zone.centroid_gps = (lat, lon)

        wp_list = generate_lawnmower_path(zone, pixel_res_m, coverage_width_m)

        # Re-index globally and optionally attach GPS
        for wp in wp_list:
            wp.idx = len(all_waypoints)
            if origin_gps:
                wp.lat, wp.lon = pixel_to_gps(wp.row_px, wp.col_px,
                                              origin_gps, pixel_res_m)
            all_waypoints.append(wp)

    # ── Flight metrics ──────────────────────────────────────────────────────────
    total_dist_m  = _compute_path_distance(all_waypoints, pixel_res_m)
    est_time_s    = total_dist_m / drone_speed if drone_speed > 0 else 0.0

    total_px      = mask.size
    stressed_px   = int((mask == 2).sum())
    crop_px       = int((mask >= 1).sum())
    stressed_m2   = stressed_px * (pixel_res_m ** 2)
    stressed_pct  = round(stressed_px / max(crop_px, 1) * 100, 2)

    covered_px    = sum(
        (z.bbox.row_max - z.bbox.row_min) * (z.bbox.col_max - z.bbox.col_min)
        for z in zones
    )
    coverage_eff  = round(min(covered_px / max(stressed_px, 1), 1.0) * 100, 2)

    return FlightPlan(
        total_waypoints=len(all_waypoints),
        total_distance_m=round(total_dist_m, 2),
        estimated_time_s=round(est_time_s, 1),
        stressed_area_m2=round(stressed_m2, 2),
        stressed_area_pct=stressed_pct,
        coverage_efficiency=coverage_eff,
        waypoints=all_waypoints,
        zones=zones,
    )


# ── GPS helpers ──────────────────────────────────────────────────────────────────

def pixel_to_gps(row_px: float, col_px: float,
                 origin_gps: Tuple[float, float],
                 pixel_res_m: float) -> Tuple[float, float]:
    """Convert (row, col) pixel → (lat, lon) given top-left origin and resolution."""
    METERS_PER_LAT = 111_320.0
    origin_lat, origin_lon = origin_gps
    delta_lat = -(row_px * pixel_res_m) / METERS_PER_LAT
    delta_lon = (col_px * pixel_res_m) / (
        METERS_PER_LAT * np.cos(np.radians(origin_lat)))
    return round(origin_lat + delta_lat, 7), round(origin_lon + delta_lon, 7)


# ── Metrics helper ────────────────────────────────────────────────────────────────

def _compute_path_distance(waypoints: List[Waypoint],
                            pixel_res_m: float) -> float:
    total = 0.0
    for i in range(1, len(waypoints)):
        dr = (waypoints[i].row_px - waypoints[i-1].row_px) * pixel_res_m
        dc = (waypoints[i].col_px - waypoints[i-1].col_px) * pixel_res_m
        total += np.sqrt(dr**2 + dc**2)
    return total


# ── JSON export ───────────────────────────────────────────────────────────────────

def flight_plan_to_json(plan: FlightPlan, save_path: str = None) -> dict:
    """Serialise FlightPlan → plain dict (UI-ready JSON)."""
    d = {
        "summary": {
            "total_waypoints":     plan.total_waypoints,
            "total_distance_m":    plan.total_distance_m,
            "estimated_time_s":    plan.estimated_time_s,
            "estimated_time_min":  round(plan.estimated_time_s / 60, 2),
            "stressed_area_m2":    plan.stressed_area_m2,
            "stressed_area_pct":   plan.stressed_area_pct,
            "coverage_efficiency": plan.coverage_efficiency,
            "n_zones":             len(plan.zones),
        },
        "zones": [
            {
                "zone_id":       z.zone_id,
                "pixel_count":   z.pixel_count,
                "severity_score": z.severity_score,
                "centroid_px":   list(z.centroid_px),
                "centroid_gps":  list(z.centroid_gps) if z.centroid_gps else None,
                "bbox": asdict(z.bbox),
            }
            for z in plan.zones
        ],
        "waypoints": [
            {
                "idx":        wp.idx,
                "row_px":     wp.row_px,
                "col_px":     wp.col_px,
                "action":     wp.action,
                "altitude_m": wp.altitude_m,
                "lat":        wp.lat,
                "lon":        wp.lon,
            }
            for wp in plan.waypoints
        ],
    }
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(d, f, indent=2)
        print(f"Flight plan saved -> {save_path}")
    return d


# ── Quick self-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Build a synthetic mask with clear contiguous stressed blobs
    mask = np.ones((256, 256), dtype=np.uint8)          # all Healthy
    mask[40:100,  30:120]  = 2                           # Stressed blob 1
    mask[140:200, 80:180]  = 2                           # Stressed blob 2
    mask[10:40,   200:256] = 0                           # Non-Crop corner

    plan = generate_full_flight_plan(mask, origin_gps=(28.7041, 77.1025))
    print(f"Zones found       : {len(plan.zones)}")
    print(f"Total waypoints   : {plan.total_waypoints}")
    print(f"Distance          : {plan.total_distance_m} m")
    print(f"Est. flight time  : {plan.estimated_time_s:.1f} s "
          f"({plan.estimated_time_s/60:.1f} min)")
    print(f"Stressed area     : {plan.stressed_area_m2} m² "
          f"({plan.stressed_area_pct}% of crop)")

    d = flight_plan_to_json(plan)
    if d['waypoints']:
        print(f"\nFirst waypoint GPS: {d['waypoints'][0]}")
