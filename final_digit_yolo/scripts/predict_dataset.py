"""对指定图片划分逐图推理，保存原始检测框（操作置信度阈值下）。"""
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

from ultralytics import YOLO, settings  # noqa: E402

settings.update({"datasets_dir": str(ROOT), "weights_dir": str(CACHE / "weights"), "runs_dir": str(PROJ / "runs")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "heldout"])
    ap.add_argument("--images-dir", default="", help="图片目录；留空时使用 final_digit/images/<split>")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model = YOLO(args.weights)
    img_dir = Path(args.images_dir) if args.images_dir else PROJ / "data" / "final_digit" / "images" / args.split
    imgs = sorted(img_dir.glob("*.jpg"))
    out = {"weights": str(args.weights), "images_dir": str(img_dir), "split": args.split, "imgsz": args.imgsz, "conf": args.conf, "iou_nms": args.iou,
           "images": {}}
    t0 = time.time()
    for img in imgs:
        r = model.predict(source=str(img), imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=100,
                          device=0, verbose=False, save=False)[0]
        preds = []
        for b in r.boxes:
            xyxy = [round(float(v), 2) for v in b.xyxy[0].tolist()]
            preds.append({"xyxy": xyxy, "cls": int(b.cls[0]), "name": str(r.names[int(b.cls[0])]),
                          "conf": round(float(b.conf[0]), 4)})
        out["images"][img.name] = {"width": int(r.orig_shape[1]), "height": int(r.orig_shape[0]), "preds": preds}
    out["seconds"] = round(time.time() - t0, 2)
    out["images_per_second"] = round(len(imgs) / max(out["seconds"], 1e-6), 2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out}: {len(imgs)} images, {sum(len(v['preds']) for v in out['images'].values())} boxes, {out['seconds']}s, {out['images_per_second']} img/s")


if __name__ == "__main__":
    main()
