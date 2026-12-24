"""用 Ultralytics 在指定划分上评估模型，保存可复算的指标 JSON。"""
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
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))

from ultralytics import YOLO, settings  # noqa: E402

settings.update({"datasets_dir": str(ROOT), "weights_dir": str(CACHE / "weights"), "runs_dir": str(PROJ / "runs")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(PROJ / "data" / "final_digit" / "data.yaml"))
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default=str(PROJ / "runs" / "eval"))
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()
    model = YOLO(args.weights)
    t0 = time.time()
    m = model.val(data=str(Path(args.data).resolve()), split=args.split, imgsz=args.imgsz,
                  conf=args.conf, iou=args.iou, batch=8, device=0, workers=2, plots=args.plots,
                  project=args.project, name=args.name, exist_ok=True, verbose=False)
    elapsed = time.time() - t0
    out = {"weights": str(args.weights), "data": str(Path(args.data).resolve()), "split": args.split, "imgsz": args.imgsz, "conf": args.conf, "iou_nms": args.iou,
           "seconds": round(elapsed, 2), "results_dict": {k: float(v) for k, v in m.results_dict.items()},
           "speed_ms_per_image": {k: float(v) for k, v in m.speed.items()},
           "per_class": {}}
    names = m.names
    box = m.box
    import numpy as np

    def arr(v):
        return np.atleast_1d(np.asarray(v, dtype=float)).reshape(-1)

    p_arr, r_arr, f1_arr, ap50_arr, ap_arr = arr(box.p), arr(box.r), arr(box.f1), arr(box.ap50), arr(box.ap)
    mp_arr, mr_arr = arr(box.mp), arr(box.mr)

    def pick(a, i):
        return float(a[i] if a.size > i else a[0])

    for i, c in enumerate(box.ap_class_index):
        c = int(c)
        out["per_class"][names[c]] = {
            "precision": round(pick(p_arr, i), 5), "recall": round(pick(r_arr, i), 5),
            "f1": round(pick(f1_arr, i), 5),
            "ap50": round(pick(ap50_arr, i), 5), "ap50_95": round(pick(ap_arr, i), 5),
            "mp": round(pick(mp_arr, i), 5), "mr": round(pick(mr_arr, i), 5),
        }
    cm = m.confusion_matrix
    out["confusion_matrix"] = {"labels": list(cm.names.values()) if isinstance(cm.names, dict) else list(cm.names),
                               "matrix": cm.matrix.tolist()}
    out["save_dir"] = str(m.save_dir)
    outdir = Path(args.project) / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["split", "imgsz", "conf", "iou_nms", "seconds", "results_dict", "speed_ms_per_image", "save_dir"]}, ensure_ascii=False))
    print("per_class:", json.dumps(out["per_class"], ensure_ascii=False))
    print("cm shape", cm.matrix.shape)


if __name__ == "__main__":
    main()
