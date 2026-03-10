"""
Per-camera detection and tracking.

Extracts frames from video, runs Roboflow inference, applies ByteTrack tracking,
and returns structured detection results per frame.
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np
import requests
import supervision as sv
from tqdm import tqdm

from config import (
    BYTETRACK_FRAME_RATE,
    BYTETRACK_LOST_TRACK_BUFFER,
    BYTETRACK_MINIMUM_MATCHING_THRESHOLD,
    BYTETRACK_TRACK_ACTIVATION_THRESHOLD,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    DEFAULT_FPS,
    INFERENCE_SIZE,
    NMS_IOU_THRESHOLD,
    ROBOFLOW_API_KEY,
    ROBOFLOW_MODEL_ID,
    ROBOFLOW_MODEL_VERSION,
    ROBOFLOW_PROJECT,
    ROBOFLOW_WORKSPACE,
)

logger = logging.getLogger(__name__)


@dataclass
class FrameDetections:
    """All detections in a single frame for one camera."""
    camera_id: int
    frame_number: int
    timestamp_sec: float
    frame: np.ndarray                    # Original frame (BGR)
    detections: sv.Detections             # supervision Detections object
    tracker_ids: Optional[np.ndarray] = None  # ByteTrack assigned IDs


@dataclass
class CameraResult:
    """Full result of processing one camera's video."""
    camera_id: int
    video_path: str
    source_fps: float
    total_source_frames: int
    extraction_fps: float
    frame_detections: List[FrameDetections] = field(default_factory=list)


# ── Roboflow Inference ──────────────────────────────────────────────────────

class RoboflowInferenceClient:
    """Handles inference via the Roboflow hosted API or a local inference server."""

    def __init__(
        self,
        api_key: str = ROBOFLOW_API_KEY,
        model_id: str = ROBOFLOW_MODEL_ID,
        local_server: Optional[str] = None,
        confidence: float = CONFIDENCE_THRESHOLD,
        iou_threshold: float = NMS_IOU_THRESHOLD,
    ):
        self.api_key = api_key
        self.model_id = model_id
        self.local_server = local_server
        self.confidence = confidence
        self.iou_threshold = iou_threshold

        if local_server:
            self.base_url = f"{local_server.rstrip('/')}"
            logger.info(f"Using local inference server: {self.base_url}")
        else:
            self.base_url = "https://detect.roboflow.com"
            logger.info(f"Using Roboflow hosted API")

        # Try to use the roboflow SDK if available, fall back to REST API
        self._use_sdk = False
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key=self.api_key)
            project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
            self._model = project.version(ROBOFLOW_MODEL_VERSION).model
            self._use_sdk = True
            logger.info("Using Roboflow SDK for inference")
        except Exception as e:
            logger.info(f"Roboflow SDK not available ({e}), using REST API")

    def _resize_for_inference(self, frame: np.ndarray, max_dim: int = 1920) -> tuple:
        """Resize frame if needed for API limits. Returns (resized_frame, scale_x, scale_y)."""
        h, w = frame.shape[:2]
        if max(h, w) <= max_dim:
            return frame, 1.0, 1.0
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, w / new_w, h / new_h

    def infer_frame(self, frame: np.ndarray) -> sv.Detections:
        """Run inference on a single BGR frame and return sv.Detections."""
        resized, sx, sy = self._resize_for_inference(frame)
        if self._use_sdk:
            dets = self._infer_sdk(resized)
        else:
            dets = self._infer_rest(resized)
        # Scale detections back to original frame size
        if (sx != 1.0 or sy != 1.0) and len(dets) > 0:
            dets.xyxy[:, [0, 2]] *= sx
            dets.xyxy[:, [1, 3]] *= sy
        return dets

    def _infer_sdk(self, frame: np.ndarray) -> sv.Detections:
        """Inference via the roboflow Python SDK."""
        # SDK expects a file path or PIL image; save to temp
        import tempfile
        tmp_path = os.path.join(tempfile.gettempdir(), "rf_infer_tmp.jpg")
        cv2.imwrite(tmp_path, frame)
        result = self._model.predict(
            tmp_path,
            confidence=int(self.confidence * 100),
            overlap=int(self.iou_threshold * 100),
        )
        preds = result.json()
        return self._parse_predictions(preds.get("predictions", []), frame.shape)

    def _infer_rest(self, frame: np.ndarray) -> sv.Detections:
        """Inference via REST API (hosted or local)."""
        # Encode frame as JPEG
        _, img_bytes = cv2.imencode(".jpg", frame)
        img_b64 = __import__("base64").b64encode(img_bytes.tobytes()).decode("utf-8")

        url = f"{self.base_url}/{self.model_id}"
        params = {
            "api_key": self.api_key,
            "confidence": int(self.confidence * 100),
            "overlap": int(self.iou_threshold * 100),
        }

        for attempt in range(3):
            try:
                resp = requests.post(
                    url,
                    params=params,
                    data=img_b64,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                return self._parse_predictions(
                    data.get("predictions", []), frame.shape
                )
            except requests.exceptions.RequestException as e:
                logger.warning(f"Inference request failed (attempt {attempt+1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    logger.error("All inference attempts failed, returning empty.")
                    return sv.Detections.empty()

    def _parse_predictions(
        self, predictions: list, frame_shape: tuple
    ) -> sv.Detections:
        """Convert Roboflow prediction list to sv.Detections."""
        if not predictions:
            return sv.Detections.empty()

        xyxy = []
        confidences = []
        class_ids = []

        for pred in predictions:
            # Roboflow returns center_x, center_y, width, height
            cx = pred["x"]
            cy = pred["y"]
            w = pred["width"]
            h = pred["height"]
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            xyxy.append([x1, y1, x2, y2])
            confidences.append(pred["confidence"])

            # Map class name to ID
            cls_name = pred.get("class", "")
            if cls_name == "dough_ball":
                class_ids.append(0)
            elif cls_name == "matzah_sheet":
                class_ids.append(1)
            else:
                # Try numeric
                try:
                    class_ids.append(int(pred.get("class_id", 0)))
                except (ValueError, TypeError):
                    class_ids.append(0)

        return sv.Detections(
            xyxy=np.array(xyxy, dtype=np.float32),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int),
        )


# ── Frame Extraction ────────────────────────────────────────────────────────

def extract_frames(
    video_path: str,
    target_fps: float = DEFAULT_FPS,
    max_duration_sec: Optional[float] = None,
) -> Generator[Tuple[int, float, np.ndarray], None, None]:
    """Yield (frame_number, timestamp_sec, frame) at the target FPS.

    Args:
        video_path: Path to the video file.
        target_fps: Desired extraction rate.  Capped at source FPS.
        max_duration_sec: Stop after this many seconds (for demo mode).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if source_fps <= 0:
        logger.warning(f"Could not determine FPS for {video_path}, assuming 30")
        source_fps = 30.0

    effective_fps = min(target_fps, source_fps)
    frame_interval = max(1, int(round(source_fps / effective_fps)))

    logger.info(
        f"Video: {video_path} | {total_frames} frames @ {source_fps:.1f} fps | "
        f"extracting every {frame_interval} frames ({effective_fps:.1f} fps)"
    )

    max_frame = total_frames
    if max_duration_sec is not None:
        max_frame = min(total_frames, int(max_duration_sec * source_fps))

    frame_idx = 0
    extracted = 0
    while frame_idx < max_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        timestamp = frame_idx / source_fps
        yield extracted, timestamp, frame
        extracted += 1
        frame_idx += frame_interval

    cap.release()
    logger.info(f"Extracted {extracted} frames from {video_path}")


# ── ByteTrack Tracker ──────────────────────────────────────────────────────

def create_byte_tracker(fps: float = BYTETRACK_FRAME_RATE) -> sv.ByteTrack:
    """Create a ByteTrack tracker instance with our default parameters."""
    return sv.ByteTrack(
        track_activation_threshold=BYTETRACK_TRACK_ACTIVATION_THRESHOLD,
        lost_track_buffer=BYTETRACK_LOST_TRACK_BUFFER,
        minimum_matching_threshold=BYTETRACK_MINIMUM_MATCHING_THRESHOLD,
        frame_rate=int(fps),
    )


# ── Per-Camera Processing ──────────────────────────────────────────────────

def process_camera(
    camera_id: int,
    video_path: str,
    inference_client: RoboflowInferenceClient,
    target_fps: float = DEFAULT_FPS,
    max_duration_sec: Optional[float] = None,
    show_progress: bool = True,
) -> CameraResult:
    """Run full detection + tracking pipeline for one camera.

    Returns a CameraResult containing per-frame detections with tracker IDs.
    """
    cap = cv2.VideoCapture(video_path)
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    effective_fps = min(target_fps, source_fps)
    tracker = create_byte_tracker(effective_fps)

    result = CameraResult(
        camera_id=camera_id,
        video_path=video_path,
        source_fps=source_fps,
        total_source_frames=total_source_frames,
        extraction_fps=effective_fps,
    )

    # Estimate total extracted frames for progress bar
    frame_interval = max(1, int(round(source_fps / effective_fps)))
    if max_duration_sec:
        est_total = int(min(max_duration_sec * effective_fps, total_source_frames / frame_interval))
    else:
        est_total = total_source_frames // frame_interval

    frame_gen = extract_frames(video_path, target_fps, max_duration_sec)
    if show_progress:
        frame_gen = tqdm(
            frame_gen,
            total=est_total,
            desc=f"Cam {camera_id}",
            unit="frame",
        )

    for frame_number, timestamp, frame in frame_gen:
        # Run inference
        detections = inference_client.infer_frame(frame)

        # Update tracker
        if len(detections) > 0:
            tracked = tracker.update_with_detections(detections)
        else:
            tracked = sv.Detections.empty()
            # Still call tracker with empty to advance internal state
            tracker.update_with_detections(tracked)

        tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else None

        fd = FrameDetections(
            camera_id=camera_id,
            frame_number=frame_number,
            timestamp_sec=timestamp,
            frame=frame,
            detections=tracked,
            tracker_ids=tracker_ids,
        )
        result.frame_detections.append(fd)

    logger.info(
        f"Camera {camera_id}: processed {len(result.frame_detections)} frames, "
        f"source FPS={source_fps:.1f}"
    )
    return result


def process_all_cameras(
    video_paths: List[str],
    inference_client: Optional[RoboflowInferenceClient] = None,
    target_fps: float = DEFAULT_FPS,
    max_duration_sec: Optional[float] = None,
    show_progress: bool = True,
) -> Dict[int, CameraResult]:
    """Process all cameras sequentially.

    Returns dict mapping camera_id -> CameraResult.
    """
    if inference_client is None:
        inference_client = RoboflowInferenceClient()

    results = {}
    for cam_id, vpath in enumerate(video_paths):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing camera {cam_id}: {vpath}")
        logger.info(f"{'='*60}")
        results[cam_id] = process_camera(
            camera_id=cam_id,
            video_path=vpath,
            inference_client=inference_client,
            target_fps=target_fps,
            max_duration_sec=max_duration_sec,
            show_progress=show_progress,
        )
    return results
