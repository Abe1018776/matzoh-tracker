#!/usr/bin/env python3
"""
CLI entry point for the multi-camera matzoh dough tracking system.

Usage examples:

  # Full pipeline with 4 videos
  python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4

  # Demo mode (first 60 seconds only)
  python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4 --demo

  # With custom calibration and zones
  python run.py --videos *.mp4 --calibration cal.json --zones zones.json

  # Interactive calibration
  python run.py --calibrate --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4

  # Generate placeholder calibration
  python run.py --calibrate --placeholder --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4

  # Use local inference server
  python run.py --videos *.mp4 --local-server http://localhost:9001
"""

import argparse
import logging
import sys
import os

# Add the script directory to path so imports work from anywhere
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet down noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Camera Matzoh Dough Tracking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Input ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--videos",
        nargs="+",
        help="Paths to 4 video files (one per camera, in order: cam0 cam1 cam2 cam3)",
    )

    # ── Mode selection ──────────────────────────────────────────────────
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run interactive calibration mode (click table corners on each camera)",
    )
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="With --calibrate: generate placeholder calibration without GUI",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help=f"Demo mode: process only the first 60 seconds of each video",
    )

    # ── Configuration ───────────────────────────────────────────────────
    parser.add_argument(
        "--calibration",
        default=None,
        help="Path to calibration JSON file (default: auto-detect or placeholder)",
    )
    parser.add_argument(
        "--zones",
        default=None,
        help="Path to worker zones JSON file (default: use built-in zones)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Frame extraction rate in FPS (default: 2.0)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence (default: 0.25)",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=50.0,
        help="Fusion distance threshold in mm (default: 50.0)",
    )
    parser.add_argument(
        "--max-lost-frames",
        type=int,
        default=10,
        help="Max frames to keep a lost global track (default: 10)",
    )

    # ── Inference ───────────────────────────────────────────────────────
    parser.add_argument(
        "--local-server",
        default=None,
        help="URL of local Roboflow inference server (e.g. http://localhost:9001)",
    )

    # ── Output ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip video output generation (CSVs and BEV snapshot only)",
    )
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Skip combined 2x2 grid video (saves time)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger("run")

    # ── Validation ──────────────────────────────────────────────────────
    if not args.videos:
        parser.error("--videos is required")

    if len(args.videos) != 4:
        parser.error(f"Exactly 4 video paths required, got {len(args.videos)}")

    # ── Calibration mode ────────────────────────────────────────────────
    if args.calibrate:
        from config import CALIBRATION_FILE, CalibrationSet

        cal_output = args.calibration or CALIBRATION_FILE

        if args.placeholder:
            logger.info("Generating placeholder calibration...")
            cal = CalibrationSet.create_placeholder()
            cal.save(cal_output)
            logger.info(f"Placeholder calibration saved to {cal_output}")
            logger.info(
                "WARNING: Edit this file with real calibration points before "
                "running the pipeline!"
            )
        else:
            from calibrate import calibrate_all_interactive
            logger.info("Starting interactive calibration...")
            logger.info(
                "For each camera, click 4 table corner points in order: "
                "TL, TR, BR, BL"
            )
            calibrate_all_interactive(args.videos, cal_output)

        return

    # ── Pipeline mode ───────────────────────────────────────────────────
    from pipeline import Pipeline

    # Auto-detect calibration file
    calibration_path = args.calibration
    if calibration_path is None:
        from config import CALIBRATION_FILE
        if os.path.isfile(CALIBRATION_FILE):
            calibration_path = CALIBRATION_FILE
            logger.info(f"Auto-detected calibration: {calibration_path}")

    pipe = Pipeline(
        video_paths=args.videos,
        output_dir=args.output_dir,
        calibration_path=calibration_path,
        zones_path=args.zones,
        fps=args.fps,
        demo_mode=args.demo,
        local_inference_server=args.local_server,
        distance_threshold=args.distance_threshold,
        max_lost_frames=args.max_lost_frames,
        confidence=args.confidence,
        skip_video_output=args.skip_video,
        skip_grid_video=args.skip_grid,
    )

    result = pipe.run()

    # Print summary
    print("\n" + "=" * 60)
    print("  TRACKING SUMMARY")
    print("=" * 60)

    worker_counts = result["worker_counts"]
    total_balls = 0
    total_sheets = 0
    for wid in sorted(worker_counts.keys()):
        wc = worker_counts[wid]
        print(f"  {wid}: {wc.dough_balls} dough balls, {wc.matzah_sheets} matzah sheets")
        total_balls += wc.dough_balls
        total_sheets += wc.matzah_sheets

    print(f"  {'─' * 40}")
    print(f"  TOTAL: {total_balls} dough balls, {total_sheets} matzah sheets")
    print(f"\n  Outputs: {result['output_dir']}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
