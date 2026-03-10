"""
Worker zone assignment and counting.

Defines configurable worker zones on the table coordinate plane and assigns
each globally-tracked object to a worker based on which zone its table-plane
position falls in.
"""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import CLASS_NAMES, DEFAULT_WORKER_ZONES, TABLE_LENGTH_MM, TABLE_WIDTH_MM
from fusion import FusedFrame, GlobalDetection

logger = logging.getLogger(__name__)


@dataclass
class WorkerZone:
    """A rectangular zone on the table plane assigned to one worker."""
    worker_id: str
    x_min_mm: float
    y_min_mm: float
    x_max_mm: float
    y_max_mm: float
    color: Tuple[int, int, int] = (200, 200, 200)

    def contains(self, x: float, y: float) -> bool:
        return (self.x_min_mm <= x <= self.x_max_mm and
                self.y_min_mm <= y <= self.y_max_mm)


@dataclass
class WorkerCount:
    """Running count of objects for one worker."""
    worker_id: str
    dough_balls: int = 0
    matzah_sheets: int = 0
    # Track which global IDs have already been counted
    counted_ids: set = field(default_factory=set)


# ── Zone Configuration ──────────────────────────────────────────────────────

ZONE_COLORS = [
    (255, 180, 100),  # light blue
    (100, 255, 180),  # light green
    (180, 100, 255),  # light purple
    (100, 200, 255),  # light orange
    (255, 100, 200),  # pink
    (200, 255, 100),  # lime
]


def load_zones_from_dict(
    zone_dict: Dict[str, Tuple[float, float, float, float]]
) -> List[WorkerZone]:
    """Create WorkerZone objects from a dict of {worker_id: (x1, y1, x2, y2)}."""
    zones = []
    for i, (wid, (x1, y1, x2, y2)) in enumerate(zone_dict.items()):
        zones.append(WorkerZone(
            worker_id=wid,
            x_min_mm=x1,
            y_min_mm=y1,
            x_max_mm=x2,
            y_max_mm=y2,
            color=ZONE_COLORS[i % len(ZONE_COLORS)],
        ))
    return zones


def load_zones_from_json(path: str) -> List[WorkerZone]:
    """Load worker zones from a JSON file.

    Expected format:
    {
        "worker_1": {"x_min": 0, "y_min": 0, "x_max": 1500, "y_max": 3000},
        ...
    }
    """
    with open(path) as f:
        data = json.load(f)
    zones = []
    for i, (wid, bounds) in enumerate(data.items()):
        zones.append(WorkerZone(
            worker_id=wid,
            x_min_mm=bounds["x_min"],
            y_min_mm=bounds["y_min"],
            x_max_mm=bounds["x_max"],
            y_max_mm=bounds["y_max"],
            color=ZONE_COLORS[i % len(ZONE_COLORS)],
        ))
    return zones


def save_zones_to_json(zones: List[WorkerZone], path: str):
    """Save worker zones to a JSON file."""
    data = {}
    for z in zones:
        data[z.worker_id] = {
            "x_min": z.x_min_mm,
            "y_min": z.y_min_mm,
            "x_max": z.x_max_mm,
            "y_max": z.y_max_mm,
        }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def get_default_zones() -> List[WorkerZone]:
    """Get the default worker zones from config."""
    return load_zones_from_dict(DEFAULT_WORKER_ZONES)


# ── Zone Assignment ─────────────────────────────────────────────────────────

def assign_detection_to_zone(
    det: GlobalDetection,
    zones: List[WorkerZone],
) -> Optional[str]:
    """Return the worker_id of the zone containing this detection, or None."""
    for zone in zones:
        if zone.contains(det.table_x, det.table_y):
            return zone.worker_id
    return None


def assign_all_detections(
    fused_frames: List[FusedFrame],
    zones: List[WorkerZone],
) -> Dict[int, str]:
    """Assign every global detection across all frames to a worker zone.

    Returns a mapping from frame-detection index to worker_id.  Also annotates
    each GlobalDetection in-place by adding a .worker_id attribute if possible.

    For counting, we track unique global IDs to avoid double-counting an object
    that persists across multiple frames.
    """
    # Track assignment per global_id (take the most common zone)
    id_zone_votes: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for ff in fused_frames:
        for det in ff.detections:
            wid = assign_detection_to_zone(det, zones)
            if wid is not None:
                id_zone_votes[det.global_id][wid] += 1

    # For each global_id, pick the zone with the most votes
    id_to_zone: Dict[int, str] = {}
    for gid, votes in id_zone_votes.items():
        best_zone = max(votes, key=votes.get)
        id_to_zone[gid] = best_zone

    return id_to_zone


# ── Counting ────────────────────────────────────────────────────────────────

def count_per_worker(
    fused_frames: List[FusedFrame],
    zones: List[WorkerZone],
) -> Tuple[Dict[str, WorkerCount], Dict[int, str]]:
    """Count dough_balls and matzah_sheets per worker.

    An object is counted once per unique global_id.  The zone is determined
    by majority-vote across all frames the object appears in.

    Returns:
        (worker_counts, id_to_zone) where worker_counts maps worker_id to
        WorkerCount and id_to_zone maps global_id to worker_id.
    """
    id_to_zone = assign_all_detections(fused_frames, zones)

    # Collect class for each global_id (take the most common)
    id_class_votes: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for ff in fused_frames:
        for det in ff.detections:
            id_class_votes[det.global_id][det.class_id] += 1

    id_to_class: Dict[int, int] = {}
    for gid, votes in id_class_votes.items():
        id_to_class[gid] = max(votes, key=votes.get)

    # Build worker counts
    worker_counts: Dict[str, WorkerCount] = {}
    for z in zones:
        worker_counts[z.worker_id] = WorkerCount(worker_id=z.worker_id)

    for gid, wid in id_to_zone.items():
        if wid not in worker_counts:
            worker_counts[wid] = WorkerCount(worker_id=wid)
        wc = worker_counts[wid]
        if gid in wc.counted_ids:
            continue
        wc.counted_ids.add(gid)
        cls = id_to_class.get(gid, 0)
        if cls == 0:
            wc.dough_balls += 1
        elif cls == 1:
            wc.matzah_sheets += 1

    return worker_counts, id_to_zone


# ── CSV Output ──────────────────────────────────────────────────────────────

def generate_tracking_csv(
    fused_frames: List[FusedFrame],
    id_to_zone: Dict[int, str],
    output_path: str,
):
    """Generate per-frame tracking CSV.

    Columns: frame_number, global_id, class, worker_id, table_x, table_y,
             confidence, seen_by_cameras
    """
    rows = []
    for ff in fused_frames:
        for det in ff.detections:
            rows.append({
                "frame_number": ff.frame_number,
                "timestamp_sec": round(ff.timestamp_sec, 3),
                "global_id": det.global_id,
                "class": det.class_name,
                "class_id": det.class_id,
                "worker_id": id_to_zone.get(det.global_id, "unassigned"),
                "table_x": round(det.table_x, 1),
                "table_y": round(det.table_y, 1),
                "confidence": round(det.confidence, 3),
                "seen_by_cameras": ",".join(str(c) for c in sorted(det.seen_by_cameras)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info(f"Tracking CSV written: {output_path} ({len(rows)} rows)")
    return df


def generate_summary_csv(
    worker_counts: Dict[str, WorkerCount],
    output_path: str,
):
    """Generate summary CSV with counts per worker.

    Columns: worker_id, total_dough_balls, total_matzah_sheets
    """
    rows = []
    for wid in sorted(worker_counts.keys()):
        wc = worker_counts[wid]
        rows.append({
            "worker_id": wid,
            "total_dough_balls": wc.dough_balls,
            "total_matzah_sheets": wc.matzah_sheets,
            "total_objects": wc.dough_balls + wc.matzah_sheets,
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info(f"Summary CSV written: {output_path}")
    return df
