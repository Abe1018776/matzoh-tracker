# Multi-Camera Matzoh Dough Tracker

Production-ready multi-camera tracking system for a matzah bakery with 4 side-view cameras around rolling tables. Uses a Roboflow YOLOv11s model to detect dough balls and matzah sheets, fuses detections across cameras onto a shared table coordinate plane, and assigns tracked objects to worker zones.

## Setup

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Placeholder Calibration

Before running the full pipeline, you need camera calibration (mapping pixel coordinates to table-plane coordinates in mm). Start with a placeholder:

```bash
python run.py --calibrate --placeholder --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4
```

This creates `calibration.json` with default values. Edit it with real measurements.

### 2. Interactive Calibration (Recommended)

If you have a display (not headless):

```bash
python run.py --calibrate --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4
```

For each camera, click the 4 table corners in order (top-left, top-right, bottom-right, bottom-left) and enter the corresponding table-plane coordinates in mm.

### 3. Run the Pipeline

```bash
# Demo mode (first 60 seconds)
python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4 --demo

# Full processing at 2 fps
python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4

# Higher FPS, custom output
python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4 \
  --fps 5 --output-dir results/ --calibration calibration.json

# Skip video generation (CSV + BEV snapshot only, much faster)
python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4 --demo --skip-video

# Use local inference server instead of Roboflow API
python run.py --videos cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4 \
  --local-server http://localhost:9001
```

## Output Files

All outputs go to `output/` (or `--output-dir`):

| File | Description |
|------|-------------|
| `tracking.csv` | Per-frame tracking data: frame, global_id, class, worker, position, confidence, cameras |
| `summary.csv` | Per-worker totals: dough_balls, matzah_sheets |
| `bev_snapshot.png` | Bird's eye view of the frame with the most detections |
| `bev_video.mp4` | Full BEV video showing all tracked objects on the table plane |
| `cam0_annotated.mp4` | Camera 0 video with detection boxes and tracker IDs |
| `cam1_annotated.mp4` | Camera 1 annotated video |
| `cam2_annotated.mp4` | Camera 2 annotated video |
| `cam3_annotated.mp4` | Camera 3 annotated video |
| `grid_video.mp4` | Combined 2x2 grid of all 4 cameras with annotations |

## Calibration

The calibration maps pixel coordinates in each camera to millimeter coordinates on the shared table plane. The `calibration.json` format:

```json
{
  "0": {
    "camera_id": 0,
    "image_points": [[384.0, 216.0], [3456.0, 216.0], [3456.0, 1944.0], [384.0, 1944.0]],
    "table_points": [[0, 0], [1500, 0], [1500, 3000], [0, 3000]]
  },
  ...
}
```

- `image_points`: 4 pixel coordinates of table corners in the camera image
- `table_points`: Corresponding 4 coordinates in mm on the table plane

## Worker Zones

Define worker zones in a JSON file:

```json
{
  "worker_1": {"x_min": 0, "y_min": 0, "x_max": 1500, "y_max": 3000},
  "worker_2": {"x_min": 1500, "y_min": 0, "x_max": 3000, "y_max": 3000},
  "worker_3": {"x_min": 0, "y_min": 3000, "x_max": 1500, "y_max": 6000},
  "worker_4": {"x_min": 1500, "y_min": 3000, "x_max": 3000, "y_max": 6000}
}
```

Use with: `--zones worker_zones.json`

## Architecture

```
run.py          CLI entry point with argparse
pipeline.py     Orchestrates all stages
config.py       Constants, model config, data classes
calibrate.py    Interactive GUI calibration + JSON I/O
inference.py    Frame extraction, Roboflow API inference, ByteTrack tracking
fusion.py       ViewTransformer projection, cross-camera clustering, global ID tracking
worker_zones.py Zone definition, assignment, counting, CSV generation
visualize.py    BEV rendering, annotated video output, grid video
```

## CLI Options

```
--videos V V V V     4 video file paths (required)
--calibrate          Run interactive calibration mode
--placeholder        Generate placeholder calibration (no GUI needed)
--demo               Process first 60 seconds only
--fps F              Frame extraction rate (default: 2.0)
--confidence C       Min detection confidence (default: 0.25)
--distance-threshold D  Fusion distance in mm (default: 50.0)
--max-lost-frames N  Frames before dropping lost track (default: 10)
--calibration FILE   Calibration JSON path
--zones FILE         Worker zones JSON path
--local-server URL   Local inference server URL
--output-dir DIR     Output directory (default: output/)
--skip-video         Skip all video outputs
--skip-grid          Skip 2x2 grid video only
-v, --verbose        Debug logging
```
