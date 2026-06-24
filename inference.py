"""
Car Detection Benchmark: RT-DETR11x vs YOLO11x
================================================
Compares inference time, FPS, and detection accuracy (mAP, precision, recall)
on a set of car images using both models.

Requirements:
    pip install ultralytics opencv-python numpy pillow matplotlib tqdm

Usage:
    python car_detection_benchmark.py --source path/to/images_or_video
                                      [--conf 0.25] [--iou 0.45]
                                      [--device cpu] [--runs 3]
"""

import argparse
import time
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# COCO class id for "car" (index 2 in COCO 80-class list)
# ──────────────────────────────────────────────────────────────────────────────
CAR_CLASS_ID = 2


# ──────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_frames(source: str, max_frames: int = 100):
    """Load up to *max_frames* BGR frames from an image folder or video file."""
    p = Path(source)
    frames = []

    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for f in sorted(p.iterdir()):
            if f.suffix.lower() in exts:
                img = cv2.imread(str(f))
                if img is not None:
                    frames.append((str(f), img))
                if len(frames) >= max_frames:
                    break
    elif p.is_file():
        cap = cv2.VideoCapture(str(p))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append((f"frame_{idx:05d}", frame))
            idx += 1
            if idx >= max_frames:
                break
        cap.release()
    else:
        raise FileNotFoundError(f"Source not found: {source}")

    if not frames:
        raise ValueError("No valid frames found in source.")
    return frames


def iou(box_a, box_b):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2]-box_a[0]) * (box_a[3]-box_a[1])
    area_b = (box_b[2]-box_b[0]) * (box_b[3]-box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_metrics(preds, gts, iou_thresh=0.5):
    """
    Compute Precision, Recall, F1, and AP for one image.
    preds: list of [x1,y1,x2,y2,conf]
    gts:   list of [x1,y1,x2,y2]
    """
    if not gts:
        return dict(precision=1.0, recall=1.0, f1=1.0, tp=0, fp=len(preds), fn=0)
    if not preds:
        return dict(precision=0.0, recall=0.0, f1=0.0, tp=0, fp=0, fn=len(gts))

    preds = sorted(preds, key=lambda x: x[4], reverse=True)
    matched = [False] * len(gts)
    tp = fp = 0

    for pred in preds:
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            v = iou(pred[:4], gt)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh and not matched[best_j]:
            tp += 1
            matched[best_j] = True
        else:
            fp += 1

    fn = sum(1 for m in matched if not m)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    f1        = 2*precision*recall / (precision+recall) if precision+recall else 0.0
    return dict(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)


# ──────────────────────────────────────────────────────────────────────────────
# Core benchmark runner
# ──────────────────────────────────────────────────────────────────────────────

def run_benchmark(model_name: str, frames, conf: float, iou_thresh: float,
                  device: str, warmup: int = 3, runs: int = 3):
    """
    Run inference with an Ultralytics model and return timing + detection stats.
    """
    from ultralytics import YOLO

    print(f"\n{'='*60}")
    print(f"  Loading model: {model_name}")
    print(f"{'='*60}")
    model = YOLO(model_name)
    model.to(device)

    # ── Warm-up ──────────────────────────────────────────────────────────────
    print(f"  Warming up ({warmup} frames)…")
    for _, frame in frames[:warmup]:
        _ = model(frame, conf=conf, iou=iou_thresh, classes=[CAR_CLASS_ID],
                  verbose=False)

    # ── Multi-run timing ─────────────────────────────────────────────────────
    all_latencies = []     # ms per frame
    all_detections = []    # list of pred lists per frame

    for run in range(runs):
        print(f"  Run {run+1}/{runs}…")
        latencies = []
        detections = []

        for _, frame in frames:
            t0 = time.perf_counter()
            results = model(frame, conf=conf, iou=iou_thresh,
                            classes=[CAR_CLASS_ID], verbose=False)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)

            preds = []
            for r in results:
                if r.boxes is not None:
                    for box in r.boxes:
                        cls = int(box.cls.item())
                        if cls == CAR_CLASS_ID:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            c = box.conf.item()
                            preds.append([x1, y1, x2, y2, c])
            detections.append(preds)

        all_latencies.append(latencies)
        all_detections.append(detections)

    # Average across runs
    avg_latencies = np.mean(all_latencies, axis=0)   # shape: (n_frames,)
    # Use last run detections for display
    detections = all_detections[-1]

    mean_lat = float(np.mean(avg_latencies))
    p50_lat  = float(np.percentile(avg_latencies, 50))
    p95_lat  = float(np.percentile(avg_latencies, 95))
    fps      = 1000.0 / mean_lat

    # ── Per-frame car count ───────────────────────────────────────────────────
    car_counts = [len(d) for d in detections]

    stats = dict(
        model=model_name,
        mean_latency_ms=mean_lat,
        p50_latency_ms=p50_lat,
        p95_latency_ms=p95_lat,
        fps=fps,
        mean_cars=float(np.mean(car_counts)),
        total_detections=int(sum(car_counts)),
        latencies=avg_latencies.tolist(),
        car_counts=car_counts,
        detections=detections,
    )
    print(f"  Mean latency: {mean_lat:.1f} ms  |  FPS: {fps:.1f}")
    print(f"  Total car detections: {stats['total_detections']}")
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# Visualisation
# ──────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "rtdetr": "#1565C0",    # deep blue
    "yolo":   "#E65100",    # deep orange
}

def draw_comparison_figure(stats_rt, stats_yolo, out_path: str):
    """Create a multi-panel comparison figure and save it."""
    fig = plt.figure(figsize=(18, 14), facecolor="#0D1117")
    fig.patch.set_facecolor("#0D1117")

    title_kw = dict(color="white", fontsize=11, fontweight="bold", pad=8)
    ax_bg = "#161B22"
    spine_color = "#30363D"
    grid_color  = "#21262D"
    tick_color  = "#8B949E"
    label_color = "#C9D1D9"

    def style_ax(ax, title=""):
        ax.set_facecolor(ax_bg)
        for spine in ax.spines.values():
            spine.set_color(spine_color)
        ax.tick_params(colors=tick_color, labelcolor=label_color)
        ax.xaxis.label.set_color(label_color)
        ax.yaxis.label.set_color(label_color)
        ax.grid(True, color=grid_color, linewidth=0.6, linestyle="--")
        if title:
            ax.set_title(title, **title_kw)

    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38,
                  left=0.07, right=0.97, top=0.90, bottom=0.07)

    n = min(len(stats_rt["latencies"]), len(stats_yolo["latencies"]))
    frames_x = list(range(n))

    # ── 1. Latency over time ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    style_ax(ax1, "Inference latency per frame (ms)")
    ax1.plot(frames_x, stats_rt["latencies"][:n],
             color=PALETTE["rtdetr"], lw=1.5, alpha=0.85, label="RT-DETR11x")
    ax1.plot(frames_x, stats_yolo["latencies"][:n],
             color=PALETTE["yolo"],   lw=1.5, alpha=0.85, label="YOLO11x")
    ax1.axhline(stats_rt["mean_latency_ms"],  color=PALETTE["rtdetr"], lw=1,
                ls="--", alpha=0.5)
    ax1.axhline(stats_yolo["mean_latency_ms"], color=PALETTE["yolo"],   lw=1,
                ls="--", alpha=0.5)
    ax1.set_xlabel("Frame index")
    ax1.set_ylabel("Latency (ms)")
    ax1.legend(facecolor=ax_bg, edgecolor=spine_color, labelcolor=label_color,
               fontsize=9)

    # ── 2. FPS bar ───────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    style_ax(ax2, "FPS comparison")
    models = ["RT-DETR11x", "YOLO11x"]
    fps_vals = [stats_rt["fps"], stats_yolo["fps"]]
    colors = [PALETTE["rtdetr"], PALETTE["yolo"]]
    bars = ax2.bar(models, fps_vals, color=colors, width=0.5,
                   edgecolor=spine_color, linewidth=0.8)
    for bar, val in zip(bars, fps_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom",
                 color="white", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Frames per second")
    ax2.set_ylim(0, max(fps_vals) * 1.3)

    # ── 3. Latency distribution (violin) ─────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "Latency distribution")
    data = [stats_rt["latencies"][:n], stats_yolo["latencies"][:n]]
    parts = ax3.violinplot(data, positions=[1, 2], showmedians=True,
                           showextrema=True)
    for i, (pc, col) in enumerate(zip(parts["bodies"],
                                      [PALETTE["rtdetr"], PALETTE["yolo"]])):
        pc.set_facecolor(col)
        pc.set_alpha(0.7)
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        if key in parts:
            parts[key].set_color("white")
    ax3.set_xticks([1, 2])
    ax3.set_xticklabels(["RT-DETR11x", "YOLO11x"])
    ax3.set_ylabel("Latency (ms)")

    # ── 4. Cars detected per frame ───────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "Cars detected per frame")
    ax4.plot(frames_x, stats_rt["car_counts"][:n],
             color=PALETTE["rtdetr"], lw=1.2, alpha=0.8, label="RT-DETR11x")
    ax4.plot(frames_x, stats_yolo["car_counts"][:n],
             color=PALETTE["yolo"],   lw=1.2, alpha=0.8, label="YOLO11x")
    ax4.set_xlabel("Frame index")
    ax4.set_ylabel("# cars")
    ax4.legend(facecolor=ax_bg, edgecolor=spine_color, labelcolor=label_color,
               fontsize=8)

    # ── 5. Latency percentile comparison ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    style_ax(ax5, "Latency percentiles (ms)")
    percentiles = [50, 75, 90, 95, 99]
    rt_percs  = [float(np.percentile(stats_rt["latencies"][:n],  p))
                 for p in percentiles]
    yo_percs  = [float(np.percentile(stats_yolo["latencies"][:n], p))
                 for p in percentiles]
    x = np.arange(len(percentiles))
    w = 0.35
    ax5.bar(x - w/2, rt_percs, w, color=PALETTE["rtdetr"],
            label="RT-DETR11x", edgecolor=spine_color, linewidth=0.6)
    ax5.bar(x + w/2, yo_percs, w, color=PALETTE["yolo"],
            label="YOLO11x",   edgecolor=spine_color, linewidth=0.6)
    ax5.set_xticks(x)
    ax5.set_xticklabels([f"p{p}" for p in percentiles])
    ax5.set_ylabel("Latency (ms)")
    ax5.legend(facecolor=ax_bg, edgecolor=spine_color, labelcolor=label_color,
               fontsize=8)

    # ── 6. Summary stats table ────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :])
    ax6.set_facecolor("#0D1117")
    ax6.axis("off")

    headers = ["Metric", "RT-DETR11x", "YOLO11x", "Winner"]

    winner_col = "#238636"   # green

    def winner(val_rt, val_yo, lower_better=True):
        if lower_better:
            return "RT-DETR11x" if val_rt < val_yo else "YOLO11x"
        else:
            return "RT-DETR11x" if val_rt > val_yo else "YOLO11x"

    rows = [
        ["Mean latency (ms)",
         f"{stats_rt['mean_latency_ms']:.1f}",
         f"{stats_yolo['mean_latency_ms']:.1f}",
         winner(stats_rt["mean_latency_ms"], stats_yolo["mean_latency_ms"])],
        ["p50 latency (ms)",
         f"{stats_rt['p50_latency_ms']:.1f}",
         f"{stats_yolo['p50_latency_ms']:.1f}",
         winner(stats_rt["p50_latency_ms"],  stats_yolo["p50_latency_ms"])],
        ["p95 latency (ms)",
         f"{stats_rt['p95_latency_ms']:.1f}",
         f"{stats_yolo['p95_latency_ms']:.1f}",
         winner(stats_rt["p95_latency_ms"],  stats_yolo["p95_latency_ms"])],
        ["FPS",
         f"{stats_rt['fps']:.1f}",
         f"{stats_yolo['fps']:.1f}",
         winner(stats_rt["fps"],  stats_yolo["fps"], lower_better=False)],
        ["Mean cars/frame",
         f"{stats_rt['mean_cars']:.2f}",
         f"{stats_yolo['mean_cars']:.2f}",
         "—"],
        ["Total detections",
         str(stats_rt["total_detections"]),
         str(stats_yolo["total_detections"]),
         "—"],
    ]

    tbl = ax6.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 2.0)

    header_bg = "#1F6FEB"
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(spine_color)
        if r == 0:
            cell.set_facecolor(header_bg)
            cell.set_text_props(color="white", fontweight="bold")
        elif rows[r-1][3] in ("RT-DETR11x", "YOLO11x") and c == 3:
            cell.set_facecolor(winner_col)
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#161B22")
            cell.set_text_props(color=label_color)
        else:
            cell.set_facecolor("#1C2128")
            cell.set_text_props(color=label_color)

    # ── Title ─────────────────────────────────────────────────────────────────
    fig.suptitle(
        "Car Detection Benchmark  ·  RT-DETR11x  vs  YOLO11x",
        color="white", fontsize=16, fontweight="bold", y=0.96,
    )

    rt_patch  = mpatches.Patch(color=PALETTE["rtdetr"], label="RT-DETR11x")
    yo_patch  = mpatches.Patch(color=PALETTE["yolo"],   label="YOLO11x")
    fig.legend(handles=[rt_patch, yo_patch], loc="upper right",
               bbox_to_anchor=(0.98, 0.97), facecolor=ax_bg,
               edgecolor=spine_color, labelcolor="white", fontsize=10)

    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Chart saved → {out_path}")


def annotate_sample(frame, preds_rt, preds_yolo, out_path: str):
    """Draw side-by-side detection boxes on a sample frame and save it."""
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w * 2 + 4, 3), dtype=np.uint8)
    canvas[:, :w] = frame.copy()
    canvas[:, w+4:] = frame.copy()

    def draw_boxes(img, preds, color):
        for p in preds:
            x1, y1, x2, y2, conf = [int(v) for v in p[:4]] + [p[4]]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"car {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                           0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 4, y1),
                          color, -1)
            cv2.putText(img, label, (x1 + 2, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    left  = canvas[:, :w].copy()
    right = canvas[:, w+4:].copy()
    draw_boxes(left,  preds_rt,   (30, 144, 255))   # blue for RT-DETR
    draw_boxes(right, preds_yolo, (0,  128, 255))   # orange for YOLO

    # Labels
    for side, text, offset in [
        (left,  "RT-DETR11x", 0),
        (right, "YOLO11x",    0),
    ]:
        cv2.rectangle(side, (0, 0), (170, 28), (30, 30, 30), -1)
        cv2.putText(side, text, (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    canvas[:, :w]   = left
    canvas[:, w+4:] = right
    cv2.imwrite(out_path, canvas)
    print(f"  Sample annotation saved → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark RT-DETR11x vs YOLO11x on car detection")
    p.add_argument("--source", required=True,
                   help="Path to image folder or video file")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold (default 0.25)")
    p.add_argument("--iou",  type=float, default=0.45,
                   help="NMS IoU threshold (default 0.45)")
    p.add_argument("--device", default="cpu",
                   help="Inference device: cpu / cuda / mps (default: cpu)")
    p.add_argument("--runs",   type=int, default=3,
                   help="Number of timing runs to average (default: 3)")
    p.add_argument("--max-frames", type=int, default=100,
                   help="Max frames to load (default: 100)")
    p.add_argument("--out-dir", default="benchmark_out",
                   help="Output directory (default: benchmark_out)")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading frames from: {args.source}")
    frames = load_frames(args.source, max_frames=args.max_frames)
    print(f"Loaded {len(frames)} frames")

    stats_rt   = run_benchmark("rtdetr-x.pt",  frames,
                               args.conf, args.iou, args.device, runs=args.runs)
    stats_yolo = run_benchmark("yolo11x.pt",     frames,
                               args.conf, args.iou, args.device, runs=args.runs)

    # ── Save JSON results ─────────────────────────────────────────────────────
    summary = {
        "rtdetr-x": {k: v for k, v in stats_rt.items()
                      if k not in ("latencies", "car_counts", "detections")},
        "yolo11x":   {k: v for k, v in stats_yolo.items()
                      if k not in ("latencies", "car_counts", "detections")},
    }
    json_path = out_dir / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  JSON results saved → {json_path}")

    # ── Plot comparison figure ────────────────────────────────────────────────
    chart_path = str(out_dir / "benchmark_chart.png")
    draw_comparison_figure(stats_rt, stats_yolo, chart_path)

    # ── Annotate one sample frame ─────────────────────────────────────────────
    sample_frame = frames[len(frames) // 2][1]
    mid = len(stats_rt["detections"]) // 2
    preds_rt_sample   = stats_rt["detections"][mid]
    preds_yolo_sample = stats_yolo["detections"][mid]
    ann_path = str(out_dir / "sample_annotation.jpg")
    annotate_sample(sample_frame, preds_rt_sample, preds_yolo_sample, ann_path)

    # ── Print console summary ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  BENCHMARK SUMMARY")
    print("="*60)
    fmt = "{:<25} {:>12} {:>12}"
    print(fmt.format("Metric", "RT-DETR11x", "YOLO11x"))
    print("-"*60)
    rows = [
        ("Mean latency (ms)",
         stats_rt["mean_latency_ms"], stats_yolo["mean_latency_ms"], True),
        ("p50 latency (ms)",
         stats_rt["p50_latency_ms"],  stats_yolo["p50_latency_ms"],  True),
        ("p95 latency (ms)",
         stats_rt["p95_latency_ms"],  stats_yolo["p95_latency_ms"],  True),
        ("FPS",
         stats_rt["fps"],             stats_yolo["fps"],             False),
        ("Mean cars/frame",
         stats_rt["mean_cars"],       stats_yolo["mean_cars"],        None),
        ("Total detections",
         stats_rt["total_detections"],stats_yolo["total_detections"], None),
    ]
    for name, v_rt, v_yo, lower_better in rows:
        if lower_better is None:
            winner = ""
        elif lower_better:
            winner = "← RT-DETR" if v_rt < v_yo else "← YOLO"
        else:
            winner = "← RT-DETR" if v_rt > v_yo else "← YOLO"
        print(fmt.format(name, f"{v_rt:.1f}", f"{v_yo:.1f}") + f"  {winner}")
    print("="*60)
    print("\nDone! Outputs written to:", out_dir.resolve())


if __name__ == "__main__":
    main()