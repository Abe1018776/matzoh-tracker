"""
Interactive calibration tool for mapping camera pixels to table coordinates.

Usage:
    python calibrate.py --videos v1.mp4 v2.mp4 v3.mp4 v4.mp4 --output calibration.json

For each camera the user clicks 4 table corner points in order:
  1. Top-left
  2. Top-right
  3. Bottom-right
  4. Bottom-left

The corresponding table-plane coordinates (in mm) are entered via the terminal
or taken from defaults.
"""

import argparse
import json
import logging
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    CalibrationSet,
    CameraCalibration,
    CALIBRATION_FILE,
    NUM_CAMERAS,
    TABLE_WIDTH_MM,
    TABLE_LENGTH_MM,
)

logger = logging.getLogger(__name__)

# ── Click state ─────────────────────────────────────────────────────────────

_click_points: List[Tuple[int, int]] = []
_current_frame: Optional[np.ndarray] = None
_window_name = "Calibration"


def _mouse_callback(event, x, y, flags, param):
    global _click_points, _current_frame
    if event == cv2.EVENT_LBUTTONDOWN and len(_click_points) < 4:
        _click_points.append((x, y))
        logger.info(f"  Point {len(_click_points)}: ({x}, {y})")
        # Draw the point
        display = _current_frame.copy()
        for i, pt in enumerate(_click_points):
            cv2.circle(display, pt, 8, (0, 0, 255), -1)
            cv2.putText(
                display,
                str(i + 1),
                (pt[0] + 12, pt[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                2,
            )
        if len(_click_points) >= 2:
            for i in range(len(_click_points) - 1):
                cv2.line(display, _click_points[i], _click_points[i + 1], (0, 255, 0), 2)
            if len(_click_points) == 4:
                cv2.line(display, _click_points[3], _click_points[0], (0, 255, 0), 2)
        cv2.imshow(_window_name, display)


def _get_first_frame(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read first frame: {video_path}")
    return frame


def calibrate_camera_interactive(
    camera_id: int,
    video_path: str,
    table_corners_mm: Optional[List[List[float]]] = None,
) -> CameraCalibration:
    """Show the first frame and let the user click 4 corner points.

    Args:
        camera_id: Camera index (0-3).
        video_path: Path to the video file.
        table_corners_mm: The 4 table-plane coordinates in mm corresponding to
            the click order.  If None, the user is prompted to enter them.

    Returns:
        CameraCalibration with the clicked pixel points and table points.
    """
    global _click_points, _current_frame

    frame = _get_first_frame(video_path)
    _current_frame = frame.copy()
    _click_points = []

    # Resize for display if too large
    h, w = frame.shape[:2]
    scale = 1.0
    if w > 1920:
        scale = 1920 / w
        display_frame = cv2.resize(frame, None, fx=scale, fy=scale)
    else:
        display_frame = frame.copy()
    _current_frame = display_frame

    print(f"\n{'='*60}")
    print(f"  Camera {camera_id}: {video_path}")
    print(f"  Resolution: {w}x{h}  (display scale: {scale:.2f})")
    print(f"  Click 4 table corners in order:")
    print(f"    1. Top-left")
    print(f"    2. Top-right")
    print(f"    3. Bottom-right")
    print(f"    4. Bottom-left")
    print(f"  Press 'r' to reset, 'q' to accept")
    print(f"{'='*60}")

    cv2.namedWindow(_window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_window_name, display_frame.shape[1], display_frame.shape[0])
    cv2.setMouseCallback(_window_name, _mouse_callback)
    cv2.imshow(_window_name, display_frame)

    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord("r"):
            _click_points = []
            cv2.imshow(_window_name, display_frame)
            print("  [Reset] Click points cleared.")
        elif key == ord("q") and len(_click_points) == 4:
            break
        elif key == 27:  # ESC
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Calibration cancelled.")

    cv2.destroyAllWindows()

    # Scale points back to original resolution
    image_points = [[pt[0] / scale, pt[1] / scale] for pt in _click_points]

    # Get table coordinates
    if table_corners_mm is None:
        print("\n  Enter table-plane coordinates (mm) for each clicked point.")
        print("  Format: x,y  (e.g. 0,0)")
        table_corners_mm = []
        labels = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"]
        for i, label in enumerate(labels):
            while True:
                try:
                    raw = input(f"    {label} ({image_points[i]}): ").strip()
                    x, y = map(float, raw.split(","))
                    table_corners_mm.append([x, y])
                    break
                except (ValueError, TypeError):
                    print("      Invalid input. Enter as: x,y")

    return CameraCalibration(
        camera_id=camera_id,
        image_points=image_points,
        table_points=table_corners_mm,
    )


def calibrate_all_interactive(
    video_paths: List[str],
    output_path: str = CALIBRATION_FILE,
) -> CalibrationSet:
    """Run interactive calibration for each camera and save results."""
    if len(video_paths) != NUM_CAMERAS:
        raise ValueError(f"Expected {NUM_CAMERAS} videos, got {len(video_paths)}")

    cal = CalibrationSet()
    for cam_id, vpath in enumerate(video_paths):
        cc = calibrate_camera_interactive(cam_id, vpath)
        cal.cameras[cam_id] = cc
        print(f"  Camera {cam_id} calibrated.")

    cal.save(output_path)
    print(f"\nCalibration saved to {output_path}")
    return cal


def calibrate_from_points(
    points_per_camera: dict,
    output_path: str = CALIBRATION_FILE,
) -> CalibrationSet:
    """Create calibration from pre-specified points (non-interactive).

    Args:
        points_per_camera: Dict mapping camera_id (int) to dict with keys
            'image_points' and 'table_points', each a list of 4 [x,y] pairs.
        output_path: Where to save the calibration JSON.
    """
    cal = CalibrationSet()
    for cam_id, pts in points_per_camera.items():
        cal.cameras[int(cam_id)] = CameraCalibration(
            camera_id=int(cam_id),
            image_points=pts["image_points"],
            table_points=pts["table_points"],
        )
    cal.save(output_path)
    logger.info(f"Calibration saved to {output_path}")
    return cal


def load_calibration(path: str = CALIBRATION_FILE) -> CalibrationSet:
    """Load a previously saved calibration."""
    return CalibrationSet.load(path)


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Camera calibration tool")
    parser.add_argument(
        "--videos",
        nargs="+",
        required=True,
        help="Paths to 4 video files (one per camera)",
    )
    parser.add_argument(
        "--output",
        default=CALIBRATION_FILE,
        help=f"Output calibration JSON (default: {CALIBRATION_FILE})",
    )
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Generate placeholder calibration without interactive GUI",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.placeholder:
        cal = CalibrationSet.create_placeholder()
        cal.save(args.output)
        print(f"Placeholder calibration saved to {args.output}")
        print("WARNING: You must replace these with real calibration points!")
    else:
        calibrate_all_interactive(args.videos, args.output)


if __name__ == "__main__":
    main()
