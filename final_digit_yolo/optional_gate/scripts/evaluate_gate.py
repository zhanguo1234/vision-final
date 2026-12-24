"""门框检测最终评估：test 集 Ultralytics 指标、val 置信度扫描、test/视频逐框统计与测距/测角误差。"""
import argparse
import csv
import json
import math
import os
import shutil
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

FX = 640 / math.tan(40 * math.pi / 180)
W_EFF = 1.556
GATES = {
    0: {"name": "gate_left", "x": -1.55, "z": 2.0, "yaw": -0.16},
    1: {"name": "gate_center", "x": 0.09, "z": 0.15, "yaw": 0.24},
    2: {"name": "gate_right", "x": 2.64, "z": -1.65, "yaw": -0.33},
}
DEPTH_BINS = [(0, 3), (3, 4.5), (4.5, 6), (6, 8), (8, 99)]
BIN_NAMES = ["<3m", "3-4.5m", "4.5-6m", "6-8m", ">=8m"]


def iou_matrix(gts, dets):
    out = np.zeros((len(gts), len(dets)), dtype=float)
    for i, g in enumerate(gts):
        gx1, gy1, gx2, gy2 = g
        ga = max(1e-9, (gx2 - gx1) * (gy2 - gy1))
        for j, d in enumerate(dets):
            dx1, dy1, dx2, dy2 = d
            ix1, iy1, ix2, iy2 = max(gx1, dx1), max(gy1, dy1), min(gx2, dx2), min(gy2, dy2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                continue
            da = max(1e-9, (dx2 - dx1) * (dy2 - dy1))
            out[i, j] = inter / (ga + da - inter)
    return out


def greedy_match(iou, thr=0.5):
    """按 IoU 从高到低一对一贪心匹配；返回 {gt_i: (det_j, iou)}。"""
    pairs = sorted(((iou[i, j], i, j) for i in range(iou.shape[0]) for j in range(iou.shape[1]) if iou[i, j] >= thr), key=lambda x: (-x[0], x[1], x[2]))
    used_g, used_d, m = set(), set(), {}
    for v, i, j in pairs:
        if i in used_g or j in used_d:
            continue
        used_g.add(i); used_d.add(j); m[i] = (j, float(v))
    return m


def preds_at(model, img, conf, iou=0.5, imgsz=800, device="0"):
    r = model.predict(source=img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False, max_det=30)[0]
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
        if cl == 0:
            out.append({"bbox": [float(v) for v in b], "conf": float(cf)})
    return out


def rel_bearing(pose, gi):
    g = GATES[gi]
    ex = pose["x"] + 0.32 * math.sin(pose["h"])
    ez = pose["z"] - 0.32 * math.cos(pose["h"])
    a = math.degrees(math.atan2(ex - g["x"], ez - g["z"])) - math.degrees(g["yaw"])
    while a > 180:
        a -= 360
    while a < -180:
        a += 360
    return a


def err_stats(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    if len(pred) == 0:
        return {"n": 0}
    e = pred - gt
    ae = np.abs(e)
    return {"n": int(len(pred)), "bias": round(float(e.mean()), 3), "mae": round(float(ae.mean()), 3), "median_ae": round(float(np.median(ae)), 3), "rmse": round(float(np.sqrt((e * e).mean())), 3), "p90_ae": round(float(np.percentile(ae, 90)), 3), "max_ae": round(float(ae.max()), 3)}


def load_capture(sessions, split):
    recs = []
    for path in sorted((PROJ / "data_v2" / "captures").glob("*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if m["split"] != split:
            continue
        recs.extend(m["records"])
    excl = {e["name"] for e in json.loads((PROJ / "splits" / "exclusions.json").read_text(encoding="utf-8"))["excluded"]}
    return [r for r in recs if r["name"] not in excl]


def load_v4_records(split):
    """按最终 dataset_v4 标签取 bbox；深度、角度和相机位姿仍来自采集记录。"""
    labels = json.loads((PROJ / "reports" / "labels_v4_by_name.json").read_text(encoding="utf-8"))
    recs = load_capture(sessions=None, split=split)
    for r in recs:
        old = {g["gate_index"]: g for g in r["labels"]}
        new = []
        for g in labels[r["name"]]:
            o = old[g["gate_index"]]
            new.append({**g, "gt": o["gt"]})
        r["labels"] = new
    return recs


def bin_index(depth):
    for i, (a, b) in enumerate(DEPTH_BINS):
        if a <= depth < b:
            return i
    return len(DEPTH_BINS) - 1


def summarize_counts(tp, fp, fn, gt):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"gt": gt, "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="gate_yolo11n_v4_clean")
    ap.add_argument("--weights", default="")
    ap.add_argument("--data", default=str(PROJ / "dataset_v4" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--raw", default=str(ROOT / "_work" / "optional_gate" / "video_raw_v2"))
    ap.add_argument("--annot", default=str(ROOT / "_work" / "optional_gate" / "video_annot_v2" / "frames"))
    ap.add_argument("--all-gt", default=str(PROJ / "reports" / "video_gt_all_v2.jsonl"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    data_yaml = args.data
    reports = PROJ / "reports"
    eval_dir = reports / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 读取训练记录
    run = PROJ / "runs" / args.run
    weights = args.weights or str(run / "weights" / "best.pt")
    rows = list(csv.DictReader((run / "results.csv").open(encoding="utf-8")))
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    summary["training"] = {"epochs": len(rows), "best_epoch": int(float(best["epoch"])), "best_val_mAP50": float(best["metrics/mAP50(B)"]), "best_val_mAP50_95": float(best["metrics/mAP50-95(B)"]), "best_val_precision": float(best["metrics/precision(B)"]), "best_val_recall": float(best["metrics/recall(B)"]), "train_seconds": float((run / "wall_time.txt").read_text().split("=")[1])}

    # 1) 最终 test：Ultralytics 标准评估（只在这里跑一次；best.pt 已固定）
    model = YOLO(weights)
    val = model.val(data=data_yaml, split="test", imgsz=args.imgsz, batch=8, device=args.device, workers=2, project=str(eval_dir), name="test", exist_ok=True, plots=True, conf=0.001, iou=0.7, verbose=False)
    rd = {k: float(v) for k, v in val.results_dict.items()}
    test_ap = {"results_dict": rd, "maps_50_95": [float(x) for x in val.box.maps], "ap50": [float(x) for x in val.box.ap50], "conf_used_for_mAP": 0.001, "nms_iou": 0.7, "match_iou_sweep": "0.50:0.95:0.05", "save_dir": str(Path(val.save_dir))}
    summary["test_ultralytics_val"] = test_ap
    for f in Path(val.save_dir).glob("*.png"):
        shutil.copyfile(f, eval_dir / ("test_" + f.name))
    print("test val:", json.dumps(rd), flush=True)

    # 2) 仅用 val 选择操作置信度：conf=0.05 低阈值推理，再在网格上过滤
    val_recs = load_v4_records("val")
    val_cache = []
    for r in val_recs:
        img = cv2.imread(str(PROJ / "dataset_v4" / "images" / "val" / (r["name"] + ".jpg")))
        dets = preds_at(model, img, 0.05, iou=0.5, imgsz=args.imgsz, device=args.device)
        val_cache.append((r, dets))
    sweep = []
    for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        tp = fp = fn = 0
        for r, dets in val_cache:
            ds = [d for d in dets if d["conf"] >= thr]
            gts = [l["bbox_xyxy"] for l in r["labels"]]
            m = greedy_match(iou_matrix(gts, [d["bbox"] for d in ds]), 0.5)
            tp += len(m); fp += len(ds) - len(m); fn += len(gts) - len(m)
        row = {"conf": thr, **summarize_counts(tp, fp, fn, len(val_recs) and sum(len(x[0]["labels"]) for x in val_cache))}
        sweep.append(row)
    max_f1 = max(x["f1"] for x in sweep)
    cands = [x for x in sweep if x["f1"] >= max_f1 - 0.001]
    chosen_row = min(cands, key=lambda x: abs(x["conf"] - 0.35))
    chosen = chosen_row["conf"]
    summary["val_conf_sweep"] = {"images": len(val_recs), "gt": sum(len(r["labels"]) for r in val_recs), "rule": "在 val 上取 F1 最高的一组阈值；对 F1 与最高值相差不超过 0.001 的阈值，取最接近 0.35 者；test 不参与此选择", "rows": sweep, "chosen_conf": chosen, "chosen_row": chosen_row}
    print("chosen conf on val:", chosen, chosen_row, flush=True)

    # 3) test 逐框统计（chosen conf, NMS IoU=.5, match IoU=.5）+ 深度/水平角误差
    test_recs = load_v4_records("test")
    tp = fp = fn = 0
    by_gate = {g["name"]: {"gt": 0, "tp": 0, "fn": 0, "fp": 0} for g in GATES.values()}
    by_water = {}
    by_bin = [{"gt": 0, "tp": 0, "fn": 0} for _ in DEPTH_BINS]
    by_rel = {"near_abs<=15deg": {"gt": 0, "tp": 0, "fn": 0}, "mid_15-30deg": {"gt": 0, "tp": 0, "fn": 0}, "oblique_>30deg": {"gt": 0, "tp": 0, "fn": 0}}
    det_rows = []
    depth_err, theta_err = [], []
    depth_err_near, theta_err_near = [], []
    near_abs, mid_abs = [], []
    for r in test_recs:
        img_path = PROJ / "dataset_v4" / "images" / "test" / (r["name"] + ".jpg")
        img = cv2.imread(str(img_path))
        dets = preds_at(model, img, chosen, iou=0.5, imgsz=args.imgsz, device=args.device)
        gts = r["labels"]
        m = greedy_match(iou_matrix([g["bbox_xyxy"] for g in gts], [d["bbox"] for d in dets]), 0.5)
        water = r["pose"]["water"]
        by_water.setdefault(water, {"gt": 0, "tp": 0, "fn": 0, "fp": 0})
        for gi, g in enumerate(gts):
            rel = rel_bearing(r["pose"], g["gate_index"])
            by_gate[g["gate_name"]]["gt"] += 1
            by_bin[bin_index(g["gt"]["depth"])]["gt"] += 1
            rk = "near_abs<=15deg" if abs(rel) <= 15 else ("mid_15-30deg" if abs(rel) <= 30 else "oblique_>30deg")
            by_rel[rk]["gt"] += 1; by_water[water]["gt"] += 1
            row = {"image": r["name"], "split": "test", "water": water, "gate_name": g["gate_name"], "gt_bbox": " ".join(str(v) for v in g["bbox_xyxy"]), "gt_depth_m": round(g["gt"]["depth"], 3), "gt_theta_deg": g["gt"]["theta"], "rel_bearing_deg": round(rel, 2), "matched": 0}
            if gi in m:
                dj, iv = m[gi]
                d = dets[dj]
                b = d["bbox"]
                w = max(1.0, b[2] - b[0]); uc = (b[0] + b[2]) / 2; vc = (b[1] + b[3]) / 2
                est_depth = FX * W_EFF / w
                est_theta = math.degrees(math.atan2(uc - 640, FX))
                tp += 1; by_gate[g["gate_name"]]["tp"] += 1; by_bin[bin_index(g["gt"]["depth"])]["tp"] += 1
                by_rel[rk]["tp"] += 1; by_water[water]["tp"] += 1
                de = est_depth - g["gt"]["depth"]; te = est_theta - g["gt"]["theta"]
                depth_err.append(de); theta_err.append(te)
                if abs(rel) <= 15:
                    depth_err_near.append(de); theta_err_near.append(te); near_abs.append(abs(rel))
                else:
                    mid_abs.append(abs(rel))
                row.update({"matched": 1, "conf": round(d["conf"], 4), "pred_bbox": " ".join(f"{v:.1f}" for v in b), "u_center": round(uc, 1), "v_center": round(vc, 1), "depth_est_m": round(est_depth, 3), "theta_est_deg": round(est_theta, 2), "depth_err_m": round(de, 3), "theta_err_deg": round(te, 2), "iou": round(iv, 4)})
            else:
                fn += 1; by_gate[g["gate_name"]]["fn"] += 1; by_bin[bin_index(g["gt"]["depth"])]["fn"] += 1; by_rel[rk]["fn"] += 1; by_water[water]["fn"] += 1
            det_rows.append(row)
        matched_d = {dj for _, (dj, _) in m.items()}
        for dj, d in enumerate(dets):
            if dj in matched_d:
                continue
            b = d["bbox"]; uc = (b[0] + b[2]) / 2; vc = (b[1] + b[3]) / 2
            fp += 1; by_water[water]["fp"] += 1
            det_rows.append({"image": r["name"], "split": "test", "water": water, "gate_name": "", "gt_bbox": "", "gt_depth_m": "", "gt_theta_deg": "", "rel_bearing_deg": "", "matched": 0, "fp": 1, "conf": round(d["conf"], 4), "pred_bbox": " ".join(f"{v:.1f}" for v in b), "u_center": round(uc, 1), "v_center": round(vc, 1), "depth_est_m": round(FX * W_EFF / max(1.0, b[2] - b[0]), 3), "theta_est_deg": round(math.degrees(math.atan2(uc - 640, FX)), 2)})
    for k in by_water:
        by_water[k].update({"precision": round(by_water[k]["tp"] / max(1, by_water[k]["tp"] + by_water[k]["fp"]), 4), "recall": round(by_water[k]["tp"] / max(1, by_water[k]["tp"] + by_water[k]["fn"]), 4)})
    for i, b in enumerate(by_bin):
        b["range"] = BIN_NAMES[i]; b["recall"] = round(b["tp"] / max(1, b["gt"]), 4)
    for k in by_rel:
        by_rel[k]["recall"] = round(by_rel[k]["tp"] / max(1, by_rel[k]["gt"]), 4)
    test_stats = {"conf": chosen, "nms_iou": 0.5, "match_iou": 0.5, "images": len(test_recs), "counts": summarize_counts(tp, fp, fn, tp + fn), "by_gate": by_gate, "by_water": by_water, "by_gt_depth": by_bin, "by_rel_bearing": by_rel, "near_frontal_note": "near = |相机到门中心方向与门法线夹角| <= 15°；深度公式按近正视推导，斜视时只是估计", "depth_error_m": {"all_matched": err_stats([r["depth_est_m"] for r in det_rows if r.get("matched")], [r["gt_depth_m"] for r in det_rows if r.get("matched")]), "near_frontal": err_stats([r["depth_est_m"] for r in det_rows if r.get("matched") and abs(r["rel_bearing_deg"]) <= 15], [r["gt_depth_m"] for r in det_rows if r.get("matched") and abs(r["rel_bearing_deg"]) <= 15])}, "theta_error_deg": {"all_matched": err_stats([r["theta_est_deg"] for r in det_rows if r.get("matched")], [r["gt_theta_deg"] for r in det_rows if r.get("matched")]), "near_frontal": err_stats([r["theta_est_deg"] for r in det_rows if r.get("matched") and abs(r["rel_bearing_deg"]) <= 15], [r["gt_theta_deg"] for r in det_rows if r.get("matched") and abs(r["rel_bearing_deg"]) <= 15])}}
    summary["test_at_chosen_conf"] = test_stats
    with (reports / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        cols = ["image", "split", "water", "gate_name", "matched", "fp", "conf", "pred_bbox", "gt_bbox", "u_center", "v_center", "depth_est_m", "depth_err_m", "theta_est_deg", "theta_err_deg", "gt_depth_m", "gt_theta_deg", "rel_bearing_deg", "iou"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in det_rows:
            w.writerow(r)
    print("test counts:", json.dumps(test_stats["counts"]), "depth near:", test_stats["depth_error_m"]["near_frontal"], "theta near:", test_stats["theta_error_deg"]["near_frontal"], flush=True)

    # 4) 视频逐帧匹配（完整 GT = 框全在画面内且 vis>=0.80；匹配阈值 IoU 0.5）
    recs = [json.loads(x) for x in (PROJ / "video" / "inference_records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    raw = Path(args.raw)
    v_by_ch = {}
    v_tp_full = v_tp_part = v_fp = v_fn_full = v_fn_part = 0
    v_depth, v_theta, v_depth_near, v_theta_near = [], [], [], []
    v_gate = {g["name"]: {"full": 0, "matched": 0} for g in GATES.values()}
    v_conf, v_depths = [], []
    v_err_frames = []
    for rec in recs:
        ch = rec["chapter"]; cf = rec["chapter_frame"]
    # 预读每章 gt 行
    gt_cache = {}
    for ch in ["01_clear", "02_training", "03_overcast"]:
        gt_cache[ch] = [json.loads(x) for x in (raw / ch / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for rec in recs:
        ch, cf = rec["chapter"], rec["chapter_frame"]
        pose = gt_cache[ch][cf]["pose"]
        c = v_by_ch.setdefault(ch, {"frames": 0, "gt_full": 0, "gt_partial": 0, "tp_full": 0, "tp_partial": 0, "fp": 0, "fn_full": 0, "fn_partial": 0, "detections": 0})
        c["frames"] += 1
        gts = rec["gt_gates"]
        dets = rec["detections"]
        full_flags = [(not g.get("clipped", False)) and g["bbox_xyxy"][0] >= 2 and g["bbox_xyxy"][1] >= 2 and g["bbox_xyxy"][2] <= 1278 and g["bbox_xyxy"][3] <= 718 and g["vis_ratio"] >= 0.80 for g in gts]
        # 出画门框的 GT 含画面外坐标，模型输出只能落在画面内，匹配前把 GT 裁到 1280x720
        gts_clip = [[max(0.0, g["bbox_xyxy"][0]), max(0.0, g["bbox_xyxy"][1]), min(1280.0, g["bbox_xyxy"][2]), min(720.0, g["bbox_xyxy"][3])] for g in gts]
        m = greedy_match(iou_matrix(gts_clip, [d["bbox"] for d in dets]), 0.5)
        c["detections"] += len(dets)
        for gi, g in enumerate(gts):
            if full_flags[gi]:
                c["gt_full"] += 1; v_gate[g["gate_name"]]["full"] += 1
            else:
                c["gt_partial"] += 1
            if gi in m:
                dj, iv = m[gi]; d = dets[dj]
                if full_flags[gi]:
                    c["tp_full"] += 1; v_tp_full += 1; v_gate[g["gate_name"]]["matched"] += 1
                    rel = rel_bearing(pose, g["gate_index"])
                    de = d["depth_m"] - g["depth"]; te = d["theta_deg"] - g["theta"]
                    v_depth.append(de); v_theta.append(te); v_depths.append(g["depth"])
                    if abs(rel) <= 15:
                        v_depth_near.append(de); v_theta_near.append(te)
                else:
                    c["tp_partial"] += 1; v_tp_part = v_tp_part + 1
            else:
                if full_flags[gi]:
                    c["fn_full"] += 1; v_fn_full += 1
                    v_err_frames.append({"global_frame": rec["global_frame"], "chapter": ch, "chapter_frame": cf, "issue": "missed_full_gt", "gate_name": g["gate_name"], "gt_depth": g["depth"], "gt_bbox": g["bbox_xyxy"]})
                else:
                    c["fn_partial"] += 1; v_fn_part += 1
        matched_d = {dj for _, (dj, _) in m.items()}
        for dj, d in enumerate(dets):
            v_conf.append(d["conf"])
            if dj not in matched_d:
                c["fp"] += 1; v_fp += 1
                v_err_frames.append({"global_frame": rec["global_frame"], "chapter": ch, "chapter_frame": cf, "issue": "false_positive", "conf": d["conf"], "pred_bbox": d["bbox"]})
    for ch, c in v_by_ch.items():
        c["recall_full"] = round(c["tp_full"] / max(1, c["gt_full"]), 4)
        c["precision_all"] = round((c["tp_full"] + c["tp_partial"]) / max(1, c["tp_full"] + c["tp_partial"] + c["fp"]), 4)
    for g in v_gate.values():
        g["recall_full"] = round(g["matched"] / max(1, g["full"]), 4)
    video_stats = {"frames": len(recs), "fps": recs[0]["fps"], "duration_s": round(len(recs) / recs[0]["fps"], 2), "conf": chosen, "nms_iou": 0.5, "match_iou": 0.5, "gt_full": v_tp_full + v_fn_full, "gt_partial_or_occluded": v_tp_part + v_fn_part, "tp_full": v_tp_full, "tp_partial": v_tp_part, "fp": v_fp, "fn_full": v_fn_full, "fn_partial": v_fn_part, "recall_full": round(v_tp_full / max(1, v_tp_full + v_fn_full), 4), "precision_all_matched_against_any_gt": round((v_tp_full + v_tp_part) / max(1, v_tp_full + v_tp_part + v_fp), 4), "by_chapter": v_by_ch, "by_gate_full": v_gate, "confidence": {"min": round(float(min(v_conf)), 3), "median": round(float(np.median(v_conf)), 3), "max": round(float(max(v_conf)), 3), "count": len(v_conf)}, "error_frames": v_err_frames}
    def stats_from_err(e):
        if not e:
            return {"n": 0}
        a = np.abs(np.asarray(e, float)); s = np.asarray(e, float)
        return {"n": int(len(e)), "bias": round(float(s.mean()), 3), "mae": round(float(a.mean()), 3), "median_ae": round(float(np.median(a)), 3), "rmse": round(float(np.sqrt((s * s).mean())), 3), "p90_ae": round(float(np.percentile(a, 90)), 3), "max_ae": round(float(a.max()), 3)}
    video_stats["depth_error_m"] = {"full_matched_all_views": stats_from_err(v_depth), "full_matched_near_frontal": stats_from_err(v_depth_near)}
    video_stats["theta_error_deg"] = {"full_matched_all_views": stats_from_err(v_theta), "full_matched_near_frontal": stats_from_err(v_theta_near)}
    video_stats["gt_full_depth_bins"] = {BIN_NAMES[i]: sum(1 for d in v_depths if bin_index(d) == i) for i in range(len(BIN_NAMES))}
    summary["video"] = video_stats
    print("video stats: frames", len(recs), "full TP/FN", v_tp_full, v_fn_full, "partial TP/FN", v_tp_part, v_fn_part, "FP", v_fp, "depth near", video_stats["depth_error_m"]["full_matched_near_frontal"], "theta near", video_stats["theta_error_deg"]["full_matched_near_frontal"], flush=True)

    # 5) 视频全可见门评估：GT 含所有可见像素>=80、裁剪后宽高>=12x20 的门，含贴边/被遮挡的部分门。
    all_gt_path = Path(args.all_gt)
    if all_gt_path.exists():
        all_gt = {}
        for line in all_gt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x = json.loads(line)
                all_gt[(x["chapter"], x["frame"])] = x
        a_tp = a_fp = a_fn = 0
        a_by_ch, a_by_gate = {}, {g["name"]: {"gt": 0, "tp": 0, "fn": 0} for g in GATES.values()}
        a_err, a_depth, a_theta, a_depth_near, a_theta_near, a_conf = [], [], [], [], [], []
        for rec in recs:
            ch, cf = rec["chapter"], rec["chapter_frame"]
            gt_frame = all_gt[(ch, cf)]
            gts = gt_frame["gates"]
            dets = rec["detections"]
            pose = gt_frame["pose"]
            c = a_by_ch.setdefault(ch, {"frames": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0, "detections": 0})
            c["frames"] += 1; c["gt"] += len(gts); c["detections"] += len(dets)
            m = greedy_match(iou_matrix([g["bbox_xyxy"] for g in gts], [d["bbox"] for d in dets]), 0.5)
            for gi, g in enumerate(gts):
                a_by_gate[g["gate_name"]]["gt"] += 1
                if gi in m:
                    dj, iv = m[gi]; d = dets[dj]
                    a_tp += 1; c["tp"] += 1; a_by_gate[g["gate_name"]]["tp"] += 1
                    rel = abs(rel_bearing(pose, g["gate_index"]))
                    de, te = d["depth_m"] - g["depth"], d["theta_deg"] - g["theta"]
                    a_depth.append(de); a_theta.append(te); a_conf.append(d["conf"])
                    if rel <= 15:
                        a_depth_near.append(de); a_theta_near.append(te)
                else:
                    a_fn += 1; c["fn"] += 1; a_by_gate[g["gate_name"]]["fn"] += 1
                    a_err.append({"global_frame": rec["global_frame"], "chapter": ch, "chapter_frame": cf, "issue": "missed_visible_gate", "gate_name": g["gate_name"], "gate_index": g["gate_index"], "depth": g["depth"], "vis_ratio": g["vis_ratio"], "clipped": g["clipped"], "bbox": g["bbox_xyxy"]})
            matched_d = {dj for _, (dj, _) in m.items()}
            for dj, d in enumerate(dets):
                if dj not in matched_d:
                    a_fp += 1; c["fp"] += 1
                    a_err.append({"global_frame": rec["global_frame"], "chapter": ch, "chapter_frame": cf, "issue": "false_positive", "conf": d["conf"], "bbox": d["bbox"]})
        for c in a_by_ch.values():
            c["precision"] = round(c["tp"] / max(1, c["tp"] + c["fp"]), 4)
            c["recall"] = round(c["tp"] / max(1, c["gt"]), 4)
        for g in a_by_gate.values():
            g["recall"] = round(g["tp"] / max(1, g["gt"]), 4)
        all_stats = {"frames": len(recs), "conf": chosen, "nms_iou": 0.5, "match_iou": 0.5,
                     "gt_inclusion": "所有可见像素>=80 且裁剪到画面后的宽>=12、高>=20 的门，含贴边和部分遮挡，不再要求面积比>=0.5 或>=0.18",
                     "counts": summarize_counts(a_tp, a_fp, a_fn, a_tp + a_fn), "by_chapter": a_by_ch, "by_gate": a_by_gate,
                     "confidence": {"min": round(float(min(a_conf)), 3), "median": round(float(np.median(a_conf)), 3), "max": round(float(max(a_conf)), 3), "count": len(a_conf)},
                     "depth_error_m": {"all_matched": stats_from_err(a_depth), "near_frontal": stats_from_err(a_depth_near)},
                     "theta_error_deg": {"all_matched": stats_from_err(a_theta), "near_frontal": stats_from_err(a_theta_near)}}
        summary["video_all_visible_gates"] = all_stats
        (reports / "video_all_gates_errors.json").write_text(json.dumps(a_err, ensure_ascii=False, indent=1), encoding="utf-8")
        print("video all-visible stats:", json.dumps(all_stats["counts"]), "by chapter", json.dumps({k: [v["gt"], v["tp"], v["fp"], v["fn"]] for k, v in a_by_ch.items()}), "by gate", json.dumps({k: [v["gt"], v["tp"], v["fn"]] for k, v in a_by_gate.items()}), flush=True)
    (reports / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (reports / "video_error_frames.json").write_text(json.dumps(v_err_frames, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", reports / "metrics_summary.json")


if __name__ == "__main__":
    main()
