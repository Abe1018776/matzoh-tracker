"""
Multi-camera spatial fusion with global ID assignment.

Projects per-camera detections onto a shared table coordinate plane using
perspective transforms (cv2.getPerspectiveTransform), then clusters detections
from different cameras using Hungarian assignment (scipy) and maintains
persistent global IDs.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment

from config import (
    CalibrationSet,
    CLASS_NAMES,
    FUSION_DISTANCE_THRESHOLD_MM,
    FUSION_MAX_LOST_FRAMES,
    NUM_CAMERAS,
    TABLE_LENGTH_MM,
    TABLE_WIDTH_MM,
)
from inference import CameraResult, FrameDetections

logger = logging.getLogger(__name__)


# ── Data structures ─────────────────────────────────────────────────────────

@dataclass
class GlobalDetection:
    """A single detection projected onto the table plane."""
    global_id: int
    class_id: int
    class_name: str
    table_x: float          # mm on table plane
    table_y: float          # mm on table plane
    confidence: float
    seen_by_cameras: Set[int]
    per_camera_tracker_ids: Dict[int, int]  # cam_id -> local tracker_id
    bbox_on_table: Optional[Tuple[float, float, float, float]] = None  # x1,y1,x2,y2 in mm
    last_seen_frame: int = 0
    frames_lost: int = 0


@dataclass
class FusedFrame:
    """All globally-tracked detections for a single time step."""
    frame_number: int
    timestamp_sec: float
    detections: List[GlobalDetection] = field(default_factory=list)


@dataclass
class CameraDetectionProjected:
    """A single camera detection projected to table coordinates."""
    camera_id: int
    local_tracker_id: Optional[int]
    class_id: int
    confidence: float
    table_xy: np.ndarray     # shape (2,) – [x, y] in mm
    pixel_xyxy: np.ndarray   # original bbox in pixel coords


# ── View Transformer ────────────────────────────────────────────────────────

class ViewTransformer:
    """Maps pixel coordinates to table-plane coordinates using a perspective
    transform (homography).  This replaces sv.ViewTransformer which was removed
    in newer supervision versions."""

    def __init__(self, source: np.ndarray, target: np.ndarray):
        """
        Args:
            source: (4, 2) array of pixel coordinates.
            target: (4, 2) array of corresponding table-plane coordinates (mm).
        """
        self.source = source.astype(np.float32)
        self.target = target.astype(np.float32)
        self.m = cv2.getPerspectiveTransform(self.source, self.target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Transform an (N, 2) array of pixel points to table-plane points."""
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.float32)
        pts = points.astype(np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.m)
        return transformed.reshape(-1, 2)


def build_view_transformers(
    calibration: CalibrationSet,
) -> Dict[int, ViewTransformer]:
    """Create a ViewTransformer for each calibrated camera."""
    transformers = {}
    for cam_id, cal in calibration.cameras.items():
        source = np.array(cal.image_points, dtype=np.float32)
        target = np.array(cal.table_points, dtype=np.float32)
        vt = ViewTransformer(source=source, target=target)
        transformers[cam_id] = vt
        logger.info(
            f"ViewTransformer for camera {cam_id}: "
            f"{source.tolist()} -> {target.tolist()}"
        )
    return transformers


# ── Projection ──────────────────────────────────────────────────────────────

def project_detections(
    frame_det: FrameDetections,
    view_transformer: ViewTransformer,
) -> List[CameraDetectionProjected]:
    """Project all detections from one frame onto the table plane.

    Uses the bottom-center of each bounding box as the anchor point
    (most stable for side-view cameras viewing objects on a table).
    """
    dets = frame_det.detections
    if dets is None or len(dets) == 0:
        return []

    # Bottom-center of each bbox
    anchors = np.zeros((len(dets), 2), dtype=np.float32)
    anchors[:, 0] = (dets.xyxy[:, 0] + dets.xyxy[:, 2]) / 2  # center x
    anchors[:, 1] = dets.xyxy[:, 3]                            # bottom y

    # Transform to table coordinates
    table_coords = view_transformer.transform_points(points=anchors)

    projected = []
    for i in range(len(dets)):
        local_id = None
        if dets.tracker_id is not None and i < len(dets.tracker_id):
            local_id = int(dets.tracker_id[i])

        projected.append(CameraDetectionProjected(
            camera_id=frame_det.camera_id,
            local_tracker_id=local_id,
            class_id=int(dets.class_id[i]) if dets.class_id is not None else 0,
            confidence=float(dets.confidence[i]) if dets.confidence is not None else 0.0,
            table_xy=table_coords[i],
            pixel_xyxy=dets.xyxy[i],
        ))

    return projected


# ── Hungarian Assignment for Cross-Camera Matching ──────────────────────────

def match_detections_across_cameras(
    projected_by_camera: Dict[int, List[CameraDetectionProjected]],
    distance_threshold: float = FUSION_DISTANCE_THRESHOLD_MM,
) -> List[List[CameraDetectionProjected]]:
    """Cluster detections from different cameras that refer to the same object.

    Uses pairwise distance on the table plane.  Detections from the *same*
    camera are never merged.

    Returns a list of clusters, where each cluster is a list of
    CameraDetectionProjected from different cameras.
    """
    # Flatten all projected detections
    all_dets: List[CameraDetectionProjected] = []
    for cam_dets in projected_by_camera.values():
        all_dets.extend(cam_dets)

    if not all_dets:
        return []

    n = len(all_dets)
    if n == 1:
        return [[all_dets[0]]]

    # Build distance matrix (only meaningful between different cameras)
    coords = np.array([d.table_xy for d in all_dets])  # (n, 2)

    # Greedy clustering: for each detection, find nearest detection from a
    # different camera within threshold
    used = [False] * n
    clusters: List[List[CameraDetectionProjected]] = []

    for i in range(n):
        if used[i]:
            continue
        cluster = [all_dets[i]]
        used[i] = True
        cameras_in_cluster = {all_dets[i].camera_id}

        # Try to merge with other detections from different cameras
        for j in range(i + 1, n):
            if used[j]:
                continue
            if all_dets[j].camera_id in cameras_in_cluster:
                continue
            # Must be same class
            if all_dets[j].class_id != all_dets[i].class_id:
                continue
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist <= distance_threshold:
                cluster.append(all_dets[j])
                used[j] = True
                cameras_in_cluster.add(all_dets[j].camera_id)

        clusters.append(cluster)

    return clusters


def merge_cluster(cluster: List[CameraDetectionProjected]) -> dict:
    """Merge a cluster of detections into a single fused detection.

    Returns a dict with: table_xy, class_id, confidence, seen_by_cameras,
    per_camera_tracker_ids.
    """
    # Weighted average position by confidence
    total_conf = sum(d.confidence for d in cluster)
    if total_conf == 0:
        total_conf = 1.0

    table_x = sum(d.table_xy[0] * d.confidence for d in cluster) / total_conf
    table_y = sum(d.table_xy[1] * d.confidence for d in cluster) / total_conf

    # Take the most common class (or highest-confidence)
    best = max(cluster, key=lambda d: d.confidence)
    class_id = best.class_id

    seen_by = {d.camera_id for d in cluster}
    per_cam_ids = {}
    for d in cluster:
        if d.local_tracker_id is not None:
            per_cam_ids[d.camera_id] = d.local_tracker_id

    max_conf = max(d.confidence for d in cluster)

    return {
        "table_xy": np.array([table_x, table_y]),
        "class_id": class_id,
        "confidence": max_conf,
        "seen_by_cameras": seen_by,
        "per_camera_tracker_ids": per_cam_ids,
    }


# ── Global Tracker ──────────────────────────────────────────────────────────

class GlobalTracker:
    """Maintains persistent global IDs across frames using Hungarian assignment.

    Each frame, we get a set of fused detections (already clustered across
    cameras).  We match them to existing global tracks based on table-plane
    distance, using scipy's linear_sum_assignment.
    """

    def __init__(
        self,
        distance_threshold: float = FUSION_DISTANCE_THRESHOLD_MM * 3,
        max_lost_frames: int = FUSION_MAX_LOST_FRAMES,
    ):
        self.distance_threshold = distance_threshold
        self.max_lost_frames = max_lost_frames
        self._next_id = 1
        self._active_tracks: Dict[int, GlobalDetection] = {}
        self._lost_tracks: Dict[int, GlobalDetection] = {}

    def _new_id(self) -> int:
        gid = self._next_id
        self._next_id += 1
        return gid

    def update(
        self, fused_detections: List[dict], frame_number: int
    ) -> List[GlobalDetection]:
        """Match new fused detections to existing global tracks.

        Args:
            fused_detections: List of merged cluster dicts from merge_cluster().
            frame_number: Current frame index.

        Returns:
            List of GlobalDetection with assigned global IDs.
        """
        # Combine active and recently-lost tracks as candidates
        candidates = {}
        candidates.update(self._active_tracks)
        candidates.update(self._lost_tracks)

        if not fused_detections:
            # Mark all active tracks as lost
            for gid, track in list(self._active_tracks.items()):
                track.frames_lost += 1
                if track.frames_lost > self.max_lost_frames:
                    del self._active_tracks[gid]
                else:
                    self._lost_tracks[gid] = track
                    del self._active_tracks[gid]
            return []

        if not candidates:
            # All detections are new
            results = []
            for det in fused_detections:
                gid = self._new_id()
                gd = GlobalDetection(
                    global_id=gid,
                    class_id=det["class_id"],
                    class_name=CLASS_NAMES.get(det["class_id"], "unknown"),
                    table_x=float(det["table_xy"][0]),
                    table_y=float(det["table_xy"][1]),
                    confidence=det["confidence"],
                    seen_by_cameras=det["seen_by_cameras"],
                    per_camera_tracker_ids=det["per_camera_tracker_ids"],
                    last_seen_frame=frame_number,
                    frames_lost=0,
                )
                self._active_tracks[gid] = gd
                results.append(gd)
            return results

        # Build cost matrix: rows=detections, cols=existing tracks
        det_coords = np.array([d["table_xy"] for d in fused_detections])
        track_ids = list(candidates.keys())
        track_coords = np.array(
            [[candidates[tid].table_x, candidates[tid].table_y] for tid in track_ids]
        )

        # Euclidean distance cost matrix
        # Shape: (num_detections, num_tracks)
        cost = np.linalg.norm(
            det_coords[:, np.newaxis, :] - track_coords[np.newaxis, :, :],
            axis=2,
        )

        # Add class mismatch penalty
        for i, det in enumerate(fused_detections):
            for j, tid in enumerate(track_ids):
                if det["class_id"] != candidates[tid].class_id:
                    cost[i, j] += 1e6  # Effectively infinite

        # Hungarian assignment
        row_indices, col_indices = linear_sum_assignment(cost)

        matched_det_indices = set()
        matched_track_ids = set()
        results = []

        for ri, ci in zip(row_indices, col_indices):
            if cost[ri, ci] > self.distance_threshold:
                continue
            tid = track_ids[ci]
            det = fused_detections[ri]
            matched_det_indices.add(ri)
            matched_track_ids.add(tid)

            # Update existing track
            track = candidates[tid]
            track.table_x = float(det["table_xy"][0])
            track.table_y = float(det["table_xy"][1])
            track.confidence = det["confidence"]
            track.seen_by_cameras = det["seen_by_cameras"]
            track.per_camera_tracker_ids = det["per_camera_tracker_ids"]
            track.class_id = det["class_id"]
            track.class_name = CLASS_NAMES.get(det["class_id"], "unknown")
            track.last_seen_frame = frame_number
            track.frames_lost = 0

            # Move back to active if it was lost
            if tid in self._lost_tracks:
                del self._lost_tracks[tid]
            self._active_tracks[tid] = track
            results.append(track)

        # Unmatched detections -> new tracks
        for i, det in enumerate(fused_detections):
            if i in matched_det_indices:
                continue
            gid = self._new_id()
            gd = GlobalDetection(
                global_id=gid,
                class_id=det["class_id"],
                class_name=CLASS_NAMES.get(det["class_id"], "unknown"),
                table_x=float(det["table_xy"][0]),
                table_y=float(det["table_xy"][1]),
                confidence=det["confidence"],
                seen_by_cameras=det["seen_by_cameras"],
                per_camera_tracker_ids=det["per_camera_tracker_ids"],
                last_seen_frame=frame_number,
                frames_lost=0,
            )
            self._active_tracks[gid] = gd
            results.append(gd)

        # Unmatched tracks -> increment lost counter
        for tid in track_ids:
            if tid in matched_track_ids:
                continue
            track = candidates[tid]
            track.frames_lost += 1
            if track.frames_lost > self.max_lost_frames:
                self._active_tracks.pop(tid, None)
                self._lost_tracks.pop(tid, None)
            else:
                if tid in self._active_tracks:
                    self._lost_tracks[tid] = self._active_tracks.pop(tid)

        return results


# ── Main Fusion Pipeline ───────────────────────────────────────────────────

class MultiCameraFusion:
    """Orchestrates projection, cross-camera matching, and global tracking."""

    def __init__(
        self,
        calibration: CalibrationSet,
        distance_threshold: float = FUSION_DISTANCE_THRESHOLD_MM,
        max_lost_frames: int = FUSION_MAX_LOST_FRAMES,
    ):
        self.transformers = build_view_transformers(calibration)
        self.distance_threshold = distance_threshold
        self.global_tracker = GlobalTracker(
            distance_threshold=distance_threshold * 3,
            max_lost_frames=max_lost_frames,
        )

    def fuse_frame(
        self,
        frame_detections_by_camera: Dict[int, FrameDetections],
        frame_number: int,
        timestamp_sec: float,
    ) -> FusedFrame:
        """Fuse detections from all cameras for one time step.

        Args:
            frame_detections_by_camera: cam_id -> FrameDetections
            frame_number: Global frame index.
            timestamp_sec: Timestamp in seconds.

        Returns:
            FusedFrame with globally-tracked detections.
        """
        # Step 1: Project each camera's detections to table plane
        projected_by_cam: Dict[int, List[CameraDetectionProjected]] = {}
        for cam_id, fd in frame_detections_by_camera.items():
            if cam_id not in self.transformers:
                logger.warning(f"No ViewTransformer for camera {cam_id}, skipping")
                continue
            projected = project_detections(fd, self.transformers[cam_id])
            if projected:
                projected_by_cam[cam_id] = projected

        # Step 2: Match detections across cameras
        clusters = match_detections_across_cameras(
            projected_by_cam, self.distance_threshold
        )

        # Step 3: Merge each cluster
        fused_dets = [merge_cluster(c) for c in clusters]

        # Step 4: Global tracking (Hungarian assignment across frames)
        global_dets = self.global_tracker.update(fused_dets, frame_number)

        return FusedFrame(
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            detections=global_dets,
        )


def run_fusion(
    camera_results: Dict[int, "CameraResult"],
    calibration: CalibrationSet,
    distance_threshold: float = FUSION_DISTANCE_THRESHOLD_MM,
    max_lost_frames: int = FUSION_MAX_LOST_FRAMES,
) -> List[FusedFrame]:
    """Run the full fusion pipeline across all frames.

    Aligns frames across cameras by frame_number index (assumes synchronized
    start times or close enough for the extraction FPS).
    """
    fusion = MultiCameraFusion(calibration, distance_threshold, max_lost_frames)

    # Determine max frame count across cameras
    max_frames = max(
        len(cr.frame_detections) for cr in camera_results.values()
    )

    # Build index: frame_number -> {cam_id: FrameDetections}
    frames_by_number: Dict[int, Dict[int, FrameDetections]] = defaultdict(dict)
    for cam_id, cr in camera_results.items():
        for fd in cr.frame_detections:
            frames_by_number[fd.frame_number][cam_id] = fd

    fused_frames = []
    for fn in sorted(frames_by_number.keys()):
        cam_fds = frames_by_number[fn]
        # Use first available timestamp
        ts = next(iter(cam_fds.values())).timestamp_sec
        fused = fusion.fuse_frame(cam_fds, fn, ts)
        fused_frames.append(fused)

    logger.info(f"Fusion complete: {len(fused_frames)} fused frames")
    return fused_frames
