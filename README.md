# Car Detection Benchmark: YOLO11x vs RT-DETR-X

A benchmarking script that compares **YOLO11x** and **RT-DETR-X** on car detection tasks using the [Ultralytics](https://github.com/ultralytics/ultralytics) framework. Measures inference latency, FPS, and detection counts, and produces a visual comparison report.

---

## Results

> Benchmarked on CPU · 100 frames · confidence 0.25 · IoU 0.45

| Metric              | RT-DETR-X  | YOLO11x    | Winner       |
|---------------------|------------|------------|--------------|
| Mean latency (ms)   | 799.5      | 410.3      | ← YOLO11x   |
| p50 latency (ms)    | 796.1      | 408.2      | ← YOLO11x   |
| p95 latency (ms)    | 871.6      | 425.4      | ← YOLO11x   |
| FPS                 | 1.25       | 2.44       | ← YOLO11x   |
| Mean cars / frame   | 19.4       | 14.3       | —            |
| Total detections    | 1944       | 1430       | —            |

**YOLO11x is ~2× faster** on CPU. RT-DETR-X detects more cars per frame (higher recall at the same confidence threshold), which may or may not be desirable depending on your false-positive tolerance.

---

## Setup

```bash
git clone https://github.com/Fatma-18/car-detection-pipeline.git
cd car-detection-pipeline

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install ultralytics opencv-python numpy matplotlib tqdm pillow
```

Download model weights (not included in repo):

```bash
# Ultralytics auto-downloads on first run, or manually:
python -c "from ultralytics import YOLO, RTDETR; YOLO('yolo11x.pt'); RTDETR('rtdetr-x.pt')"
```

---

## Usage

```bash
python inference.py --source path/to/images_or_video
```

### Options

| Flag           | Default        | Description                              |
|----------------|----------------|------------------------------------------|
| `--source`     | *(required)*   | Path to image folder or video file       |
| `--conf`       | `0.25`         | Confidence threshold                     |
| `--iou`        | `0.45`         | NMS IoU threshold                        |
| `--device`     | `cpu`          | `cpu` / `cuda` / `mps`                  |
| `--runs`       | `3`            | Timing runs to average                   |
| `--max-frames` | `100`          | Max frames to process                    |
| `--out-dir`    | `benchmark_out`| Output directory for results             |

### Example

```bash
# Run on GPU with custom thresholds
python inference.py --source ./images --device cuda --conf 0.3 --runs 5
```

---

## Outputs

After running, `benchmark_out/` will contain:

| File                      | Description                                  |
|---------------------------|----------------------------------------------|
| `benchmark_results.json`  | Raw latency/FPS/detection metrics            |
| `benchmark_chart.png`     | Side-by-side bar chart comparison            |
| `sample_annotation.jpg`   | Mid-sequence frame annotated by both models  |

---

## Notes

- Only COCO class `car` (class id `2`) is counted in detections.
- Models are loaded fresh per benchmark run; warm-up is included in the timing loop.
- For GPU benchmarking, CUDA synchronization (`torch.cuda.synchronize()`) is applied before/after each inference call to get accurate wall-clock times.

---

## Requirements

- Python 3.9+
- `ultralytics >= 8.0`
- `opencv-python`
- `matplotlib`
- `numpy`
- `tqdm`
- `pillow`
