"""
Configuration constants and default parameters for the matzoh tracking system.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
import os

# ── Roboflow Model ──────────────────────────────────────────────────────────
ROBOFLOW_API_KEY = "et77e5WN236DcwxlGxBN"
ROBOFLOW_WORKSPACE = "g4-v94lf"
ROBOFLOW_PROJECT = "new-object-detection-dataset-2026"
ROBOFLOW_MODEL_VERSION = 8
ROBOFLOW_MODEL_ID = f"{ROBOFLOW_PROJECT}/{ROBOFLOW_MODEL_VERSION}"

# ── Class mapping ───────────────────────────────────────────────────────────
CLASS_NAMES = {0: "dough_ball", 1: "matzah_sheet"}
CLASS_COLORS = {
    0: (0, 200, 255),   # orange-yellow for dough_ball
    1: (0, 255, 100),   # green for matzah_sheet
}

# ── Camera definitions ──────────────────────────────────────────────────────
NUM_CAMERAS = 4
CAMERA_RESOLUTIONS = {
    0: (3840, 2160),  # Rolling table 1 - 4K
    1: (3840, 2160),  # Rolling table 2 - 4K
    2: (2688, 1520),  # Rolling table 3
    3: (2688, 1520),  # Rolling table 4
}

# ── Inference ───────────────────────────────────────────────────────────────
DEFAULT_FPS = 2.0               # Frames per second to extract for processing
CONFIDENCE_THRESHOLD = 0.25     # Minimum detection confidence
NMS_IOU_THRESHOLD = 0.45        # Non-max suppression IoU threshold
INFERENCE_SIZE = 640            # Inference image size (pixels)

# ── Tracking (ByteTrack per camera) ─────────────────────────────────────────
BYTETRACK_TRACK_ACTIVATION_THRESHOLD = 0.25
BYTETRACK_LOST_TRACK_BUFFER = 30      # Frames to keep lost track
BYTETRACK_MINIMUM_MATCHING_THRESHOLD = 0.8
BYTETRACK_FRAME_RATE = 2              # Must match extraction FPS

# ── Multi-camera fusion ────────────────────────────────────────────────────
FUSION_DISTANCE_THRESHOLD_MM = 50.0   # Max distance (mm) to consider same object
FUSION_MAX_LOST_FRAMES = 10           # Frames before dropping a global track
FUSION_IOU_COST_WEIGHT = 0.0          # Not used for spatial, kept for extensibility
FUSION_DISTANCE_COST_WEIGHT = 1.0

# ── Bird's Eye View ────────────────────────────────────────────────────────
# Table plane dimensions in mm (adjust to your actual table)
TABLE_WIDTH_MM = 3000.0    # X dimension
TABLE_LENGTH_MM = 6000.0   # Y dimension
BEV_SCALE = 0.2            # Pixels per mm in BEV image
BEV_WIDTH = int(TABLE_WIDTH_MM * BEV_SCALE)
BEV_HEIGHT = int(TABLE_LENGTH_MM * BEV_SCALE)
BEV_MARGIN = 40            # Pixel margin around BEV

# ── Worker zones ────────────────────────────────────────────────────────────
# Each zone is defined as (x_min_mm, y_min_mm, x_max_mm, y_max_mm) on the
# table coordinate plane.  Adjust these to match your actual worker positions.
DEFAULT_WORKER_ZONES: Dict[str, Tuple[float, float, float, float]] = {
    "worker_1": (0, 0, 1500, 3000),
    "worker_2": (1500, 0, 3000, 3000),
    "worker_3": (0, 3000, 1500, 6000),
    "worker_4": (1500, 3000, 3000, 6000),
}

# ── Output ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
CALIBRATION_FILE = "calibration.json"
DEMO_DURATION_SEC = 60


@dataclass
class CameraCalibration:
    """Stores the four table-corner pixel coordinates for one camera."""
    camera_id: int
    image_points: List[List[float]]  # 4 points in pixel coords [[x,y], ...]
    table_points: List[List[float]]  # 4 corresponding points in mm coords

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "image_points": self.image_points,
            "table_points": self.table_points,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CameraCalibration":
        return cls(
            camera_id=d["camera_id"],
            image_points=d["image_points"],
            table_points=d["table_points"],
        )


@dataclass
class CalibrationSet:
    """Full calibration for all cameras."""
    cameras: Dict[int, CameraCalibration] = field(default_factory=dict)

    def save(self, path: str):
        data = {str(k): v.to_dict() for k, v in self.cameras.items()}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CalibrationSet":
        with open(path, "r") as f:
            data = json.load(f)
        cs = cls()
        for k, v in data.items():
            cs.cameras[int(k)] = CameraCalibration.from_dict(v)
        return cs

    @classmethod
    def create_placeholder(cls) -> "CalibrationSet":
        """Create a placeholder calibration with identity-like mappings.

        These assume the table corners are at the image corners scaled down.
        You MUST replace these with real calibration points.
        """
        cs = cls()
        for cam_id in range(NUM_CAMERAS):
            w, h = CAMERA_RESOLUTIONS[cam_id]
            # Placeholder: map image corners to table corners
            # Camera 0 and 1 see the top half of the table, 2 and 3 see bottom half
            if cam_id == 0:
                table_pts = [[0, 0], [1500, 0], [1500, 3000], [0, 3000]]
            elif cam_id == 1:
                table_pts = [[1500, 0], [3000, 0], [3000, 3000], [1500, 3000]]
            elif cam_id == 2:
                table_pts = [[0, 3000], [1500, 3000], [1500, 6000], [0, 6000]]
            else:
                table_pts = [[1500, 3000], [3000, 3000], [3000, 6000], [1500, 6000]]

            image_pts = [
                [w * 0.1, h * 0.1],
                [w * 0.9, h * 0.1],
                [w * 0.9, h * 0.9],
                [w * 0.1, h * 0.9],
            ]
            cs.cameras[cam_id] = CameraCalibration(
                camera_id=cam_id,
                image_points=image_pts,
                table_points=table_pts,
            )
        return cs
