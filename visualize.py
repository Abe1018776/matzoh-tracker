"""
Visualization: BEV rendering, annotated camera videos, and combined grid.
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from config import (
    BEV_HEIGHT,
    BEV_MARGIN,
    BEV_SCALE,
    BEV_WIDTH,
    CLASS_COLORS,
    CLASS_NAMES,
    TABLE_LENGTH_MM,
    TABLE_WIDTH_MM,
)
from fusion import FusedFrame, GlobalDetection
from inference import CameraResult, FrameDetections
from worker_zones import WorkerZone

logger = logging.getLogger(__name__)

# ── BEV Rendering ──────────────────────────────────────────────────────────


def _mm_to_bev(x_mm: float, y_mm: float) -> Tuple[int, int]:
    """Convert table-plane mm coordinates to BEV pixel coordinates."""
    px = int(x_mm * BEV_SCALE) + BEV_MARGIN
    py = int(y_mm * BEV_SCALE) + BEV_MARGIN
    return px, py


def render_bev_frame(
    fused_frame: FusedFrame,
    zones: Optional[List[WorkerZone]] = None,
    id_to_zone: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    """Render a single BEV frame showing all detections with global IDs.

    Args:
        fused_frame: The fused detections for this time step.
        zones: Worker zones to draw.
        id_to_zone: Mapping from global_id to worker_id for color coding.

    Returns:
        BGR image of the BEV.
    """
    total_w = BEV_WIDTH + 2 * BEV_MARGIN
    total_h = BEV_HEIGHT + 2 * BEV_MARGIN
    bev = np.ones((total_h, total_w, 3), dtype=np.uint8) * 40  # dark gray bg

    # Draw table outline
    tl = _mm_to_bev(0, 0)
    br = _mm_to_bev(TABLE_WIDTH_MM, TABLE_LENGTH_MM)
    cv2.rectangle(bev, tl, br, (100, 100, 100), 2)

    # Draw worker zones
    if zones:
        for z in zones:
            z_tl = _mm_to_bev(z.x_min_mm, z.y_min_mm)
            z_br = _mm_to_bev(z.x_max_mm, z.y_max_mm)
            # Semi-transparent fill
            overlay = bev.copy()
            cv2.rectangle(overlay, z_tl, z_br, z.color, -1)
            cv2.addWeighted(overlay, 0.15, bev, 0.85, 0, bev)
            cv2.rectangle(bev, z_tl, z_br, z.color, 1)
            # Zone label
            label_x = (z_tl[0] + z_br[0]) // 2 - 30
            label_y = (z_tl[1] + z_br[1]) // 2
            cv2.putText(
                bev, z.worker_id, (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, z.color, 1,
            )

    # Draw detections
    for det in fused_frame.detections:
        px, py = _mm_to_bev(det.table_x, det.table_y)
        color = CLASS_COLORS.get(det.class_id, (255, 255, 255))
        radius = 12 if det.class_id == 0 else 18  # balls smaller than sheets

        cv2.circle(bev, (px, py), radius, color, -1)
        cv2.circle(bev, (px, py), radius, (255, 255, 255), 1)

        # Global ID label
        label = f"G{det.global_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(
            bev, label, (px - tw // 2, py - radius - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
        )

        # Camera indicator
        cams = ",".join(str(c) for c in sorted(det.seen_by_cameras))
        cv2.putText(
            bev, f"c{cams}", (px - 8, py + radius + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1,
        )

    # Frame info
    cv2.putText(
        bev,
        f"Frame {fused_frame.frame_number}  t={fused_frame.timestamp_sec:.1f}s  "
        f"objs={len(fused_frame.detections)}",
        (10, total_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
    )

    # Legend
    y_leg = 20
    for cls_id, cls_name in CLASS_NAMES.items():
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        cv2.circle(bev, (total_w - 120, y_leg), 8, color, -1)
        cv2.putText(
            bev, cls_name, (total_w - 105, y_leg + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1,
        )
        y_leg += 22

    return bev


def save_bev_video(
    fused_frames: List[FusedFrame],
    output_path: str,
    fps: float = 2.0,
    zones: Optional[List[WorkerZone]] = None,
    id_to_zone: Optional[Dict[int, str]] = None,
):
    """Write a BEV video from fused frames."""
    if not fused_frames:
        logger.warning("No fused frames to render BEV video")
        return

    # Render first frame to get dimensions
    sample = render_bev_frame(fused_frames[0], zones, id_to_zone)
    h, w = sample.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for ff in tqdm(fused_frames, desc="BEV video", unit="frame"):
        bev = render_bev_frame(ff, zones, id_to_zone)
        writer.write(bev)

    writer.release()
    logger.info(f"BEV video saved: {output_path} ({len(fused_frames)} frames)")


def save_bev_snapshot(
    fused_frame: FusedFrame,
    output_path: str,
    zones: Optional[List[WorkerZone]] = None,
    id_to_zone: Optional[Dict[int, str]] = None,
):
    """Save a single BEV frame as an image."""
    bev = render_bev_frame(fused_frame, zones, id_to_zone)
    cv2.imwrite(output_path, bev)
    logger.info(f"BEV snapshot saved: {output_path}")


# ── Per-Camera Annotated Video ──────────────────────────────────────────────

def annotate_frame(
    frame: np.ndarray,
    frame_det: FrameDetections,
    global_ids: Optional[Dict[int, int]] = None,
    id_to_zone: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    """Draw detection boxes and tracker IDs on a camera frame.

    Args:
        frame: BGR image.
        frame_det: Detections for this frame.
        global_ids: Optional mapping from local tracker_id to global_id.
        id_to_zone: Optional mapping from global_id to worker_id.

    Returns:
        Annotated BGR image.
    """
    annotated = frame.copy()
    dets = frame_det.detections

    if dets is None or len(dets) == 0:
        # Draw camera info
        cv2.putText(
            annotated,
            f"Cam {frame_det.camera_id} | F{frame_det.frame_number} | {frame_det.timestamp_sec:.1f}s",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
        )
        return annotated

    for i in range(len(dets)):
        x1, y1, x2, y2 = dets.xyxy[i].astype(int)
        cls_id = int(dets.class_id[i]) if dets.class_id is not None else 0
        conf = float(dets.confidence[i]) if dets.confidence is not None else 0.0
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))

        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Build label
        cls_name = CLASS_NAMES.get(cls_id, "?")
        label_parts = [f"{cls_name} {conf:.2f}"]

        if dets.tracker_id is not None and i < len(dets.tracker_id):
            local_id = int(dets.tracker_id[i])
            label_parts.append(f"T{local_id}")

            # Add global ID if available
            if global_ids and local_id in global_ids:
                gid = global_ids[local_id]
                label_parts.append(f"G{gid}")
                if id_to_zone and gid in id_to_zone:
                    label_parts.append(id_to_zone[gid])

        label = " | ".join(label_parts)

        # Label background
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1
        )
        cv2.putText(
            annotated, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
        )

    # Camera info overlay
    cv2.putText(
        annotated,
        f"Cam {frame_det.camera_id} | F{frame_det.frame_number} | "
        f"{frame_det.timestamp_sec:.1f}s | {len(dets)} dets",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
    )

    return annotated


def save_annotated_video(
    camera_result: CameraResult,
    output_path: str,
    fps: float = 2.0,
    global_id_map: Optional[Dict[int, Dict[int, int]]] = None,
    id_to_zone: Optional[Dict[int, str]] = None,
    max_width: int = 1920,
):
    """Write an annotated video for one camera.

    Args:
        camera_result: All frame detections for this camera.
        output_path: Output video path.
        fps: Output video FPS.
        global_id_map: frame_number -> {local_tracker_id: global_id}
        id_to_zone: global_id -> worker_id
        max_width: Resize frames if wider than this.
    """
    if not camera_result.frame_detections:
        logger.warning(f"No frames for camera {camera_result.camera_id}")
        return

    first_frame = camera_result.frame_detections[0].frame
    h, w = first_frame.shape[:2]
    scale = 1.0
    if w > max_width:
        scale = max_width / w
        w = max_width
        h = int(h * scale)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    cam_id = camera_result.camera_id
    for fd in tqdm(
        camera_result.frame_detections,
        desc=f"Annotate cam {cam_id}",
        unit="frame",
    ):
        gids = None
        if global_id_map and fd.frame_number in global_id_map:
            gids = global_id_map[fd.frame_number]

        annotated = annotate_frame(fd.frame, fd, gids, id_to_zone)

        if scale != 1.0:
            annotated = cv2.resize(annotated, (w, h))

        writer.write(annotated)

    writer.release()
    logger.info(
        f"Annotated video saved: {output_path} "
        f"({len(camera_result.frame_detections)} frames)"
    )


# ── Combined 2x2 Grid ──────────────────────────────────────────────────────

def save_grid_video(
    camera_results: Dict[int, CameraResult],
    output_path: str,
    fps: float = 2.0,
    grid_cell_size: Tuple[int, int] = (960, 540),
    global_id_map: Optional[Dict[int, Dict[int, Dict[int, int]]]] = None,
    id_to_zone: Optional[Dict[int, str]] = None,
):
    """Write a 2x2 grid video combining all 4 cameras.

    Args:
        camera_results: cam_id -> CameraResult.
        output_path: Output video path.
        fps: Output FPS.
        grid_cell_size: (width, height) of each cell.
        global_id_map: cam_id -> frame_number -> {local_id: global_id}
        id_to_zone: global_id -> worker_id
    """
    cw, ch = grid_cell_size
    grid_w = cw * 2
    grid_h = ch * 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (grid_w, grid_h))

    # Find max frame count
    max_frames = max(
        len(cr.frame_detections) for cr in camera_results.values()
    )

    # Position mapping: cam 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right
    positions = {0: (0, 0), 1: (cw, 0), 2: (0, ch), 3: (cw, ch)}

    for fi in tqdm(range(max_frames), desc="Grid video", unit="frame"):
        grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

        for cam_id in range(4):
            cr = camera_results.get(cam_id)
            if cr is None or fi >= len(cr.frame_detections):
                # Draw blank cell with camera label
                ox, oy = positions.get(cam_id, (0, 0))
                cv2.putText(
                    grid, f"Cam {cam_id} - no data",
                    (ox + 20, oy + ch // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 1,
                )
                continue

            fd = cr.frame_detections[fi]
            gids = None
            if global_id_map and cam_id in global_id_map:
                cam_map = global_id_map[cam_id]
                if fd.frame_number in cam_map:
                    gids = cam_map[fd.frame_number]

            annotated = annotate_frame(fd.frame, fd, gids, id_to_zone)
            resized = cv2.resize(annotated, (cw, ch))

            ox, oy = positions[cam_id]
            grid[oy:oy + ch, ox:ox + cw] = resized

        writer.write(grid)

    writer.release()
    logger.info(f"Grid video saved: {output_path} ({max_frames} frames)")


# ── Build Global ID Map for Visualization ───────────────────────────────────

def build_global_id_map(
    fused_frames: List[FusedFrame],
) -> Dict[int, Dict[int, Dict[int, int]]]:
    """Build cam_id -> frame_number -> {local_tracker_id: global_id} mapping.

    This is used by the annotated video renderer to display global IDs
    on per-camera frames.
    """
    # cam_id -> frame_number -> {local_id: global_id}
    gid_map: Dict[int, Dict[int, Dict[int, int]]] = {}

    for ff in fused_frames:
        for det in ff.detections:
            for cam_id, local_id in det.per_camera_tracker_ids.items():
                if cam_id not in gid_map:
                    gid_map[cam_id] = {}
                if ff.frame_number not in gid_map[cam_id]:
                    gid_map[cam_id][ff.frame_number] = {}
                gid_map[cam_id][ff.frame_number][local_id] = det.global_id

    return gid_map
