"""训练门框 YOLO11n 单类检测器（可选任务）。运行记录写入 optional_gate/runs/<name>。"""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJ = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE / "ultralytics_config"))
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))

from ultralytics import YOLO, settings  # noqa: E402

settings.update({"datasets_dir": str(ROOT), "weights_dir": str(CACHE / "weights"), "runs_dir": str(PROJ / "runs")})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gate_yolo11n_v4_clean")
    ap.add_argument("--model", default=str(CACHE / "weights" / "yolo11n.pt"))
    ap.add_argument("--data", default=str(PROJ / "dataset_v4" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()

    run_dir = PROJ / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_args_cli.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=1), encoding="utf-8")
    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0, workers=args.workers,
        project=str(PROJ / "runs"), name=args.name, exist_ok=True, seed=args.seed, deterministic=True,
        patience=args.patience, optimizer="auto", lr0=0.001, fliplr=0.5, flipud=0.0, erasing=0.0,
        mosaic=1.0, mixup=0.0, scale=0.5, close_mosaic=10, degrees=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, plots=True, val=True, save=True, save_period=-1, amp=True, cache=False, verbose=True,
    )
    (run_dir / "wall_time.txt").write_text(f"train_seconds={time.time() - t0:.1f}\n", encoding="utf-8")
    print("train done:", run_dir, "seconds", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
