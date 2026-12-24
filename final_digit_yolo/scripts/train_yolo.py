"""训练 YOLO11n 数字检测模型。所有随机种子、增强和训练参数显式记录，便于复现。"""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
CACHE = ROOT / "cache"
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE / "ultralytics_config"))
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))

from ultralytics import YOLO, settings  # noqa: E402

settings.update({"datasets_dir": str(ROOT), "weights_dir": str(CACHE / "weights"), "runs_dir": str(PROJ / "runs")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=str(CACHE / "weights" / "yolo11n.pt"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--fliplr", type=float, default=0.0)
    ap.add_argument("--flipud", type=float, default=0.0)
    ap.add_argument("--erasing", type=float, default=0.0)
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--degrees", type=float, default=0.0)
    ap.add_argument("--hsv-h", type=float, default=0.015)
    ap.add_argument("--hsv-s", type=float, default=0.7)
    ap.add_argument("--hsv-v", type=float, default=0.4)
    ap.add_argument("--data", default=str(PROJ / "data" / "final_digit" / "data.yaml"))
    args = ap.parse_args()

    run_dir = PROJ / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_args_cli.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=1), encoding="utf-8")
    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0, workers=args.workers,
        project=str(PROJ / "runs"), name=args.name, exist_ok=True, seed=args.seed, deterministic=True,
        patience=args.patience, optimizer=args.optimizer, lr0=args.lr0,
        fliplr=args.fliplr, flipud=args.flipud, erasing=args.erasing, mosaic=args.mosaic, mixup=args.mixup,
        scale=args.scale, close_mosaic=args.close_mosaic, degrees=args.degrees,
        hsv_h=args.hsv_h, hsv_s=args.hsv_s, hsv_v=args.hsv_v,
        plots=True, val=True, save=True, save_period=-1, amp=True, cache=False, verbose=True,
    )
    (run_dir / "wall_time.txt").write_text(f"train_seconds={time.time()-t0:.1f}\n", encoding="utf-8")
    print("train done:", run_dir, "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
