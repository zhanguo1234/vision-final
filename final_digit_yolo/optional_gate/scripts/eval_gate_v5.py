"""门框 v5 评估：val 输入尺寸控制变量、val 置信度选择、冻结后 test 标准指标与逐框统计。"""
import argparse
import csv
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

GATES = {0: {"name": "gate_left", "x": -1.55, "z": 2.0, "yaw": -0.16}, 1: {"name": "gate_center", "x": 0.09, "z": 0.15, "yaw": 0.24}, 2: {"name": "gate_right", "x": 2.64, "z": -1.65, "yaw": -0.33}}
OUT = PROJ / "reports" / "v5"
WEIGHTS = PROJ / "runs" / "gate_yolo11n_v5_edge800_e40" / "weights" / "best.pt"
DATA = PROJ / "dataset_v5" / "data.yaml"


def iou_matrix(gts, dets):
    out = np.zeros((len(gts), len(dets)), dtype=float)
    for i, g in enumerate(gts):
        gx1, gy1, gx2, gy2 = g
        ga = max(1e-9, (gx2 - gx1) * (gy2 - gy1))
        for j, d in enumerate(dets):
            dx1, dy1, dx2, dy2 = d
            ix1, iy1, ix2, iy2 = max(gx1, dx1), max(gy1, dy1), min(gx2, dx2), min(gy2, dy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter > 0:
                da = max(1e-9, (dx2 - dx1) * (dy2 - dy1))
                out[i, j] = inter / (ga + da - inter)
    return out


def greedy_match(iou, thr=0.5):
    pairs = sorted(((iou[i, j], i, j) for i in range(iou.shape[0]) for j in range(iou.shape[1]) if iou[i, j] >= thr), key=lambda x: (-x[0], x[1], x[2]))
    used_g, used_d, m = set(), set(), {}
    for v, i, j in pairs:
        if i in used_g or j in used_d:
            continue
        used_g.add(i); used_d.add(j); m[i] = (j, float(v))
    return m


def preds_at(model, img, conf, iou=0.5, imgsz=800):
    r = model.predict(source=img, imgsz=imgsz, conf=conf, iou=iou, device="0", verbose=False, max_det=30)[0]
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
        if cl == 0:
            out.append({"bbox": [float(v) for v in b], "conf": float(cf)})
    return out


def load_records(split):
    """test/val 图像与 v4 相同，沿用 v4 逐框标签和采集记录中的位姿/深度信息。"""
    labels = json.loads((PROJ / "reports" / "labels_v4_by_name.json").read_text(encoding="utf-8"))
    recs = []
    for path in sorted((PROJ / "data_v2" / "captures").glob("*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if m["split"] == split:
            recs.extend(m["records"])
    excl = {e["name"] for e in json.loads((PROJ / "splits" / "exclusions.json").read_text(encoding="utf-8"))["excluded"]}
    out = []
    for r in recs:
        if r["name"] in excl:
            continue
        old = {g["gate_index"]: g for g in r["labels"]}
        new = [{**g, "gt": old[g["gate_index"]]["gt"]} for g in labels[r["name"]]]
        out.append({**r, "labels": new})
    return out


def summarize(tp, fp, fn, gt):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"gt": gt, "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def control(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sz in [int(x) for x in args.sizes.split(",")]:
        model = YOLO(str(WEIGHTS))
        t0 = time.perf_counter()
        val = model.val(data=str(DATA), split="val", imgsz=sz, batch=8, device="0", workers=2, project=str(OUT / "input_control"), name=f"val_{sz}", exist_ok=True, plots=True, conf=0.001, iou=0.7, verbose=False)
        rd = {k: float(v) for k, v in val.results_dict.items()}
        elapsed = time.perf_counter() - t0
        row = {"imgsz": sz, "precision": rd.get("metrics/precision(B)"), "recall": rd.get("metrics/recall(B)"), "mAP50": rd.get("metrics/mAP50(B)"), "mAP50_95": rd.get("metrics/mAP50-95(B)"), "val_seconds_including_load": round(elapsed, 2), "ultralytics_speed_ms_per_image": {k: round(float(v), 3) for k, v in (val.speed or {}).items()}}
        rows.append(row)
        print("CONTROL", json.dumps(row), flush=True)
    (OUT / "input_control.json").write_text(json.dumps({"weights": str(WEIGHTS), "data": str(DATA), "split": "val", "conf_for_map": 0.001, "nms_iou": 0.7, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def final(args):
    OUT.mkdir(parents=True, exist_ok=True)
    imgsz = args.imgsz
    model = YOLO(str(WEIGHTS))
    t0 = time.perf_counter()
    tv = model.val(data=str(DATA), split="test", imgsz=imgsz, batch=8, device="0", workers=2, project=str(PROJ / "reports" / "eval"), name="test_v5", exist_ok=True, plots=True, conf=0.001, iou=0.7, verbose=False)
    rd = {k: float(v) for k, v in tv.results_dict.items()}
    summary = {"weights": str(WEIGHTS), "imgsz": imgsz, "test_standard": {"precision": rd.get("metrics/precision(B)"), "recall": rd.get("metrics/recall(B)"), "mAP50": rd.get("metrics/mAP50(B)"), "mAP50_95": rd.get("metrics/mAP50-95(B)"), "conf_for_map": 0.001, "nms_iou": 0.7, "match_iou": "0.50:0.95:0.05", "seconds": round(time.perf_counter() - t0, 2), "save_dir": str(tv.save_dir)}}
    print("TEST STANDARD", json.dumps(summary["test_standard"]), flush=True)

    val_recs = load_records("val")
    cache = []
    for r in val_recs:
        img = cv2.imread(str(PROJ / "dataset_v5" / "images" / "val" / (r["name"] + ".jpg")))
        cache.append((r, preds_at(model, img, 0.05, imgsz=imgsz)))
    sweep = []
    for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        tp = fp = fn = 0
        for r, dets in cache:
            ds = [d for d in dets if d["conf"] >= thr]
            gts = [g["bbox_xyxy"] for g in r["labels"]]
            m = greedy_match(iou_matrix(gts, [d["bbox"] for d in ds]), 0.5)
            tp += len(m); fp += len(ds) - len(m); fn += len(gts) - len(m)
        sweep.append({"conf": thr, **summarize(tp, fp, fn, sum(len(r["labels"]) for r, _ in cache))})
    best = max(x["f1"] for x in sweep)
    chosen_row = min([x for x in sweep if x["f1"] >= best - 0.001], key=lambda x: abs(x["conf"] - 0.35))
    chosen = chosen_row["conf"]
    summary["val_conf_sweep"] = {"images": len(val_recs), "gt": sum(len(r["labels"]) for r in val_recs), "nms_iou": 0.5, "match_iou": 0.5, "rule": "val 上取 F1 最高值；F1 与最高值相差不超过 0.001 的候选中取最接近 0.35 者；test 不参与选择", "rows": sweep, "chosen_conf": chosen, "chosen_row": chosen_row}
    print("CHOSEN", chosen, json.dumps(chosen_row), flush=True)

    test_recs = load_records("test")
    tp = fp = fn = 0
    by_gate = {g["name"]: {"gt": 0, "tp": 0, "fn": 0, "fp": 0} for g in GATES.values()}
    by_water, rows, fps, fns = {}, [], [], []
    for r in test_recs:
        img = cv2.imread(str(PROJ / "dataset_v5" / "images" / "test" / (r["name"] + ".jpg")))
        dets = preds_at(model, img, chosen, imgsz=imgsz)
        gts = r["labels"]
        m = greedy_match(iou_matrix([g["bbox_xyxy"] for g in gts], [d["bbox"] for d in dets]), 0.5)
        water = r["pose"]["water"]
        by_water.setdefault(water, {"gt": 0, "tp": 0, "fn": 0, "fp": 0})
        for gi, g in enumerate(gts):
            by_gate[g["gate_name"]]["gt"] += 1
            by_water[water]["gt"] += 1
            row = {"image": r["name"], "water": water, "gate_name": g["gate_name"], "matched": 0, "fp": 0, "gt_bbox": " ".join(str(round(v, 1)) for v in g["bbox_xyxy"]), "gt_clipped": int(bool(g.get("clipped")))}
            if gi in m:
                dj, iv = m[gi]
                d = dets[dj]; b = d["bbox"]
                tp += 1; by_gate[g["gate_name"]]["tp"] += 1; by_water[water]["tp"] += 1
                row.update({"matched": 1, "conf": round(d["conf"], 4), "pred_bbox": " ".join(f"{v:.1f}" for v in b), "iou": round(iv, 4)})
            else:
                fn += 1; by_gate[g["gate_name"]]["fn"] += 1; by_water[water]["fn"] += 1
                fns.append({"image": r["name"], "water": water, "gate": g["gate_name"], "gt_bbox": [round(v, 1) for v in g["bbox_xyxy"]], "clipped": bool(g.get("clipped"))})
            rows.append(row)
        matched_d = {dj for _, (dj, _) in m.items()}
        for dj, d in enumerate(dets):
            if dj in matched_d:
                continue
            b = d["bbox"]; fp += 1; by_water[water]["fp"] += 1
            row = {"image": r["name"], "water": water, "gate_name": "", "matched": 0, "fp": 1, "conf": round(d["conf"], 4), "pred_bbox": " ".join(f"{v:.1f}" for v in b), "gt_bbox": ""}
            rows.append(row)
            fps.append({"image": r["name"], "water": water, "conf": round(d["conf"], 4), "pred_bbox": [round(v, 1) for v in b]})
    for k in by_gate:
        v = by_gate[k]; v["recall"] = round(v["tp"] / max(1, v["gt"]), 4)
    for k in by_water:
        v = by_water[k]; v.update({"precision": round(v["tp"] / max(1, v["tp"] + v["fp"]), 4), "recall": round(v["tp"] / max(1, v["tp"] + v["fn"]), 4)})
    summary["test_at_chosen_conf"] = {"conf": chosen, "nms_iou": 0.5, "match_iou": 0.5, "images": len(test_recs), "counts": summarize(tp, fp, fn, tp + fn), "by_gate": by_gate, "by_water": by_water, "false_positives": fps, "false_negatives": fns}
    with (OUT / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        cols = ["image", "water", "gate_name", "matched", "fp", "conf", "pred_bbox", "gt_bbox", "iou", "gt_clipped"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow(r)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("TEST COUNTS", json.dumps(summary["test_at_chosen_conf"]["counts"]), flush=True)
    print("BY GATE", json.dumps(by_gate), flush=True)
    print("FP", len(fps), json.dumps(fps[:20]), flush=True)
    print("FN", len(fns), json.dumps(fns[:20]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["control", "final"], required=True)
    ap.add_argument("--sizes", default="800,960,1024")
    ap.add_argument("--imgsz", type=int, default=800)
    a = ap.parse_args()
    control(a) if a.phase == "control" else final(a)
