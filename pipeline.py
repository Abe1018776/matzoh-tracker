"""
Main pipeline orchestrating all stages:
  1. Video frame extraction + per-camera inference
  2. Calibration loading
  3. Multi-camera spatial fusion
  4. Worker zone assignment + counting
  5. Output generation (CSV, BEV, annotated videos)
"""

import logging
import os
import time
from typing import Dict, List, Optional

from config import (
    CALIBRATION_FILE,
    CalibrationSet,
    DEFAULT_FPS,
    DEMO_DURATION_SEC,
    FUSION_DISTANCE_THRESHOLD_MM,
    FUSION_MAX_LOST_FRAMES,
    NUM_CAMERAS,
    OUTPUT_DIR,
    ROBOFLOW_API_KEY,
    ROBOFLOW_MODEL_ID,
)
from inference import (
    CameraResult,
    RoboflowInferenceClient,
    process_all_cameras,
)
from fusion import FusedFrame, MultiCameraFusion, run_fusion
from worker_zones import (
    WorkerZone,
    count_per_worker,
    generate_summary_csv,
    generate_tracking_csv,
    get_default_zones,
    load_zones_from_json,
)
from visualize import (
    build_global_id_map,
    save_annotated_video,
    save_bev_snapshot,
    save_bev_video,
    save_grid_video,
)

logger = logging.getLogger(__name__)


class Pipeline:
    """Full multi-camera dough tracking pipeline."""

    def __init__(
        self,
        video_paths: List[str],
        output_dir: str = OUTPUT_DIR,
        calibration_path: Optional[str] = None,
        zones_path: Optional[str] = None,
        fps: float = DEFAULT_FPS,
        demo_mode: bool = False,
        local_inference_server: Optional[str] = None,
        distance_threshold: float = FUSION_DISTANCE_THRESHOLD_MM,
        max_lost_frames: int = FUSION_MAX_LOST_FRAMES,
        confidence: float = 0.25,
        skip_video_output: bool = False,
        skip_grid_video: bool = False,
    ):
        if len(video_paths) != NUM_CAMERAS:
            raise ValueError(
                f"Expected {NUM_CAMERAS} video paths, got {len(video_paths)}"
            )

        for vp in video_paths:
            if not os.path.isfile(vp):
                raise FileNotFoundError(f"Video not found: {vp}")

        self.video_paths = video_paths
        self.output_dir = output_dir
        self.calibration_path = calibration_path
        self.zones_path = zones_path
        self.fps = fps
        self.demo_mode = demo_mode
        self.max_duration_sec = DEMO_DURATION_SEC if demo_mode else None
        self.local_inference_server = local_inference_server
        self.distance_threshold = distance_threshold
        self.max_lost_frames = max_lost_frames
        self.confidence = confidence
        self.skip_video_output = skip_video_output
        self.skip_grid_video = skip_grid_video

        # Results (populated during run)
        self.camera_results: Optional[Dict[int, CameraResult]] = None
        self.calibration: Optional[CalibrationSet] = None
        self.fused_frames: Optional[List[FusedFrame]] = None
        self.zones: Optional[List[WorkerZone]] = None
        self.id_to_zone: Optional[Dict[int, str]] = None

    def _ensure_output_dir(self):
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"Output directory: {self.output_dir}")

    def _load_calibration(self):
        if self.calibration_path and os.path.isfile(self.calibration_path):
            logger.info(f"Loading calibration from {self.calibration_path}")
            self.calibration = CalibrationSet.load(self.calibration_path)
        else:
            logger.warning(
                "No calibration file found. Using placeholder calibration. "
                "Run with --calibrate to create a real calibration."
            )
            self.calibration = CalibrationSet.create_placeholder()
            # Save it for reference
            placeholder_path = os.path.join(self.output_dir, "calibration_placeholder.json")
            self.calibration.save(placeholder_path)
            logger.info(f"Placeholder calibration saved to {placeholder_path}")

    def _load_zones(self):
        if self.zones_path and os.path.isfile(self.zones_path):
            logger.info(f"Loading worker zones from {self.zones_path}")
            self.zones = load_zones_from_json(self.zones_path)
        else:
            logger.info("Using default worker zones")
            self.zones = get_default_zones()

    def run(self):
        """Execute the full pipeline."""
        t_start = time.time()
        self._ensure_output_dir()

        # ── Stage 1: Inference ──────────────────────────────────────────
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 1: Per-Camera Detection + Tracking")
        logger.info("=" * 70)

        inference_client = RoboflowInferenceClient(
            api_key=ROBOFLOW_API_KEY,
            model_id=ROBOFLOW_MODEL_ID,
            local_server=self.local_inference_server,
            confidence=self.confidence,
        )

        self.camera_results = process_all_cameras(
            video_paths=self.video_paths,
            inference_client=inference_client,
            target_fps=self.fps,
            max_duration_sec=self.max_duration_sec,
            show_progress=True,
        )

        for cam_id, cr in self.camera_results.items():
            total_dets = sum(
                len(fd.detections) for fd in cr.frame_detections
                if fd.detections is not None
            )
            logger.info(
                f"  Camera {cam_id}: {len(cr.frame_detections)} frames, "
                f"{total_dets} total detections"
            )

        # ── Stage 2: Calibration ────────────────────────────────────────
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 2: Loading Calibration")
        logger.info("=" * 70)
        self._load_calibration()

        # ── Stage 3: Fusion ─────────────────────────────────────────────
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 3: Multi-Camera Spatial Fusion")
        logger.info("=" * 70)

        self.fused_frames = run_fusion(
            camera_results=self.camera_results,
            calibration=self.calibration,
            distance_threshold=self.distance_threshold,
            max_lost_frames=self.max_lost_frames,
        )

        total_global_dets = sum(len(ff.detections) for ff in self.fused_frames)
        unique_global_ids = set()
        for ff in self.fused_frames:
            for det in ff.detections:
                unique_global_ids.add(det.global_id)
        logger.info(
            f"  {len(self.fused_frames)} fused frames, "
            f"{total_global_dets} total detections, "
            f"{len(unique_global_ids)} unique global IDs"
        )

        # ── Stage 4: Worker Zones ───────────────────────────────────────
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 4: Worker Zone Assignment")
        logger.info("=" * 70)

        self._load_zones()
        worker_counts, self.id_to_zone = count_per_worker(
            self.fused_frames, self.zones
        )

        for wid, wc in sorted(worker_counts.items()):
            logger.info(
                f"  {wid}: {wc.dough_balls} dough_balls, "
                f"{wc.matzah_sheets} matzah_sheets"
            )

        # ── Stage 5: Output ─────────────────────────────────────────────
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 5: Generating Outputs")
        logger.info("=" * 70)

        # CSV outputs
        tracking_csv = os.path.join(self.output_dir, "tracking.csv")
        generate_tracking_csv(self.fused_frames, self.id_to_zone, tracking_csv)

        summary_csv = os.path.join(self.output_dir, "summary.csv")
        generate_summary_csv(worker_counts, summary_csv)

        # BEV snapshot of the last frame with most detections
        if self.fused_frames:
            best_frame = max(self.fused_frames, key=lambda ff: len(ff.detections))
            bev_path = os.path.join(self.output_dir, "bev_snapshot.png")
            save_bev_snapshot(best_frame, bev_path, self.zones, self.id_to_zone)

        # Video outputs
        if not self.skip_video_output:
            # BEV video
            bev_video_path = os.path.join(self.output_dir, "bev_video.mp4")
            save_bev_video(
                self.fused_frames, bev_video_path,
                fps=self.fps, zones=self.zones, id_to_zone=self.id_to_zone,
            )

            # Per-camera annotated videos
            gid_map = build_global_id_map(self.fused_frames)
            for cam_id, cr in self.camera_results.items():
                cam_video_path = os.path.join(
                    self.output_dir, f"cam{cam_id}_annotated.mp4"
                )
                cam_gid_map = gid_map.get(cam_id, {})
                save_annotated_video(
                    cr, cam_video_path,
                    fps=self.fps,
                    global_id_map=cam_gid_map,
                    id_to_zone=self.id_to_zone,
                )

            # Combined grid video
            if not self.skip_grid_video:
                grid_path = os.path.join(self.output_dir, "grid_video.mp4")
                save_grid_video(
                    self.camera_results, grid_path,
                    fps=self.fps,
                    global_id_map=gid_map,
                    id_to_zone=self.id_to_zone,
                )

        elapsed = time.time() - t_start
        logger.info("\n" + "=" * 70)
        logger.info(f"PIPELINE COMPLETE in {elapsed:.1f}s")
        logger.info(f"Outputs in: {self.output_dir}/")
        logger.info("=" * 70)

        return {
            "fused_frames": self.fused_frames,
            "worker_counts": worker_counts,
            "id_to_zone": self.id_to_zone,
            "output_dir": self.output_dir,
        }
