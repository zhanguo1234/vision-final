"""按 IoU=0.5 贪心匹配五段推理视频的逐帧检测结果，统计完整目标、边缘截断目标、错分、漏检、FP 与覆盖。"""
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
VIDS = ["vid_01", "vid_02", "vid_03", "vid_04", "vid_05"]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter) if aa + ab - inter > 0 else 0.0


def match_frame(gts, preds, thr=0.5):
    pairs = []
    for gi, g in enumerate(gts):
        for pi, p in enumerate(preds):
            v = iou(g["box"], p["xyxy"])
            if v >= thr:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)
    ug, up, matched = set(), set(), []
    for v, gi, pi in pairs:
        if gi in ug or pi in up:
            continue
        ug.add(gi)
        up.add(pi)
        matched.append((gi, pi, v))
    return matched, ug, up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(ROOT / "_work" / "video_infer"))
    ap.add_argument("--frames-dir", default=str(PROJ / "videos" / "gt"))
    ap.add_argument("--out-dir", default=str(PROJ / "reports" / "video_infer"))
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()
    work, frames_root, out = Path(args.work_dir), Path(args.frames_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    per_class_all = defaultdict(lambda: defaultdict(int))
    pred_class_all = Counter()
    group_all = {True: Counter(), False: Counter()}
    fp_cat_all = Counter()
    errors = {"misclass": [], "miss": [], "fp": [], "duplicate_fp": []}
    class_frames = defaultdict(list)
    sizes = defaultdict(list)
    for vid in VIDS:
        pf = work / vid / "preds.json"
        if not pf.exists():
            continue
        d = json.loads(pf.read_text(encoding="utf-8"))
        frames = d["frames"]
        frames_gt = json.loads((frames_root / vid / "frames.json").read_text(encoding="utf-8"))
        c = Counter()
        pc = {k: Counter() for k in range(10)}
        pred_class = Counter()
        groups = {True: Counter(), False: Counter()}
        fp_cats = Counter()
        multi = {k: 0 for k in ["gt_frames", "correct_frames", "correct2_frames", "all_correct_frames"]}
        size_conf = []
        for fr in frames:
            idx = fr["frame"]
            gts = []
            for g in frames_gt[idx]["boxes"]:
                x1, y1, x2, y2 = g["clipped"]
                gts.append({"box": (x1, y1, x2, y2), "digit": g["digit"], "full": bool(g.get("full", True))})
            preds = fr["preds"]
            matched, ug, up = match_frame(gts, preds, args.iou)
            ng_correct = 0
            for gi, pi, v in matched:
                g, p = gts[gi], preds[pi]
                c["gt"] += 1
                groups[g["full"]]["gt"] += 1
                pc[g["digit"]]["gt"] += 1
                if g["digit"] == p["cls"]:
                    c["tp"] += 1
                    ng_correct += 1
                    groups[g["full"]]["tp"] += 1
                    pc[g["digit"]]["correct"] += 1
                    w, h = g["box"][2] - g["box"][0], g["box"][3] - g["box"][1]
                    sizes[g["digit"]].append((w, h))
                    size_conf.append({"conf": p["conf"], "w": w, "h": h})
                    class_frames[g["digit"]].append({"vid": vid, "frame": idx, "phase": fr["phase"], "stop": fr["stop"],
                                                     "conf": p["conf"], "box": [round(g["box"][0], 1), round(g["box"][1], 1),
                                                                                round(g["box"][2], 1), round(g["box"][3], 1)]})
                else:
                    c["miscls"] += 1
                    groups[g["full"]]["miscls"] += 1
                    pc[g["digit"]]["miscls"] += 1
                    errors["misclass"].append({"vid": vid, "frame": idx, "phase": fr["phase"], "stop": fr["stop"],
                                               "gt": g["digit"], "pred": p["cls"], "full": g["full"],
                                               "conf": p["conf"], "iou": round(v, 3),
                                               "gt_box": [round(x, 1) for x in g["box"]], "pred_box": p["xyxy"]})
            for gi, g in enumerate(gts):
                if gi not in ug:
                    c["gt"] += 1
                    c["missed"] += 1
                    groups[g["full"]]["gt"] += 1
                    groups[g["full"]]["missed"] += 1
                    pc[g["digit"]]["gt"] += 1
                    pc[g["digit"]]["missed"] += 1
                    errors["miss"].append({"vid": vid, "frame": idx, "phase": fr["phase"], "stop": fr["stop"],
                                           "gt": g["digit"], "full": g["full"],
                                           "gt_box": [round(x, 1) for x in g["box"]],
                                           "best_iou": round(max([iou(g["box"], p["xyxy"]) for p in preds] or [0.0]), 3)})
            for pi, p in enumerate(preds):
                c["pred"] += 1
                pred_class[p["cls"]] += 1
                pred_class_all[p["cls"]] += 1
                if pi not in up:
                    c["fp"] += 1
                    pc[p["cls"]]["fp"] += 1
                    gb = tuple(p["xyxy"])
                    best = max([(iou(gb, g["box"]), g["full"], g["digit"]) for g in gts] or [(0.0, None, None)])
                    cat = "duplicate_or_overlap_ge_0.5" if best[0] >= 0.5 else ("box_offset_0.3_0.5" if best[0] >= 0.3 else "other_lt_0.3")
                    fp_cats[cat] += 1
                    rec = {"vid": vid, "frame": idx, "phase": fr["phase"], "stop": fr["stop"], "pred": p["cls"],
                           "conf": p["conf"], "box": p["xyxy"], "best_gt_iou": round(best[0], 3),
                           "best_gt": best[2], "best_gt_full": best[1], "category": cat}
                    errors["fp"].append(rec)
                    if best[0] >= 0.5:
                        errors["duplicate_fp"].append(rec)
            multi["gt_frames"] += len(gts) >= 2
            multi["correct_frames"] += ng_correct >= 1
            multi["correct2_frames"] += ng_correct >= 2
            multi["all_correct_frames"] += len(gts) >= 1 and ng_correct == len(gts)
        per_class = {}
        for k in range(10):
            pck = pc[k]
            predn = pred_class[k]
            p_val = pck["correct"] / max(predn, 1)
            r_val = pck["correct"] / max(pck["gt"], 1)
            per_class[str(k)] = {**{key: pck[key] for key in ["gt", "correct", "fp", "missed", "miscls"]}, "pred": predn,
                                 "precision": round(p_val, 4), "recall": round(r_val, 4),
                                 "f1": round(2 * p_val * r_val / max(p_val + r_val, 1e-9), 4)}
            for key in ["gt", "correct", "fp", "missed", "miscls"]:
                per_class_all[str(k)][key] += pck[key]
        meta = json.loads((frames_root / vid / "meta.json").read_text(encoding="utf-8"))
        summary[vid] = {"name": meta["name"], "water": meta["water"], "frames": len(frames), "gt": c["gt"], "pred": c["pred"],
                        "tp": c["tp"], "miscls": c["miscls"], "missed": c["missed"], "fp": c["fp"],
                        "precision": round(c["tp"] / max(c["pred"], 1), 4),
                        "recall": round(c["tp"] / max(c["gt"], 1), 4),
                        "f1": round(2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["missed"] + c["miscls"], 1), 4),
                        "per_class": per_class,
                        "groups": {("full" if key else "partial"): dict(groups[key]) for key in (True, False)},
                        "fp_categories": dict(fp_cats), "multi": multi, "size_conf": size_conf}
        for key in (True, False):
            group_all[key].update(groups[key])
        fp_cat_all.update(fp_cats)
    if not summary:
        raise SystemExit("没有找到预测结果")
    totals = {k: sum(v[k] for v in summary.values()) for k in ["gt", "pred", "tp", "miscls", "missed", "fp"]}
    totals["precision"] = round(totals["tp"] / max(totals["pred"], 1), 4)
    totals["recall"] = round(totals["tp"] / max(totals["gt"], 1), 4)
    totals["f1"] = round(2 * totals["tp"] / max(2 * totals["tp"] + totals["fp"] + totals["missed"] + totals["miscls"], 1), 4)
    totals["per_class"] = {}
    for k in range(10):
        t = per_class_all[str(k)]
        predn = pred_class_all[k]
        p_val = t["correct"] / max(predn, 1)
        r_val = t["correct"] / max(t["gt"], 1)
        totals["per_class"][str(k)] = {**{key: t[key] for key in ["gt", "correct", "fp", "missed", "miscls"]}, "pred": predn,
                                       "precision": round(p_val, 4), "recall": round(r_val, 4),
                                       "f1": round(2 * p_val * r_val / max(p_val + r_val, 1e-9), 4)}
    totals["groups"] = {("full" if key else "partial"): dict(group_all[key]) for key in (True, False)}
    totals["fp_categories"] = dict(fp_cat_all)
    coverage = {}
    for k in range(10):
        lst = class_frames[k]
        by_vid = {}
        for vid in VIDS:
            xs = [x for x in lst if x["vid"] == vid]
            by_vid[vid] = {"correct_frames": len(xs), "distinct_stops": len({x["stop"] for x in xs if x["stop"] is not None}),
                           "phases": sorted({x["phase"] for x in xs if x["phase"] is not None})}
        ws, hs = [x[0] for x in sizes[k]], [x[1] for x in sizes[k]]
        coverage[str(k)] = {"correct_frames_total": len(lst), "distinct_stops_total": len({(x["vid"], x["stop"]) for x in lst if x["stop"] is not None}),
                            "videos_with_correct": sum(1 for v in VIDS if by_vid[v]["correct_frames"] > 0),
                            "width_px": {"min": round(min(ws), 1), "median": round(statistics.median(ws), 1), "max": round(max(ws), 1)},
                            "height_px": {"min": round(min(hs), 1), "median": round(statistics.median(hs), 1), "max": round(max(hs), 1)},
                            "by_video": by_vid,
                            "examples": [{k2: x[k2] for k2 in ("vid", "frame", "stop", "phase", "conf", "box")} for x in lst[:8]]}
    out_doc = {"match_iou": args.iou, "conf": d["conf"], "imgsz": d["imgsz"], "weights": d["weights"], "gt_source": str(frames_root),
               "note": "GT 使用逐帧跟踪框的真实可见区域 clipped；按 full 标记区分完整目标与边缘截断目标。",
               "summary": summary, "totals": totals, "coverage": coverage}
    (out / "video_metrics.json").write_text(json.dumps(out_doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "video_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "video_per_class.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "gt", "pred", "correct", "miscls", "missed", "fp", "precision", "recall", "f1"])
        for k in range(10):
            t = totals["per_class"][str(k)]
            w.writerow([k, t["gt"], t["pred"], t["correct"], t["miscls"], t["missed"], t["fp"], t["precision"], t["recall"], t["f1"]])
    print("视频总计:", json.dumps(totals, ensure_ascii=False))
    print(f"{'vid':7} {'frames':>6} {'gt':>5} {'TP':>5} {'错分':>4} {'漏检':>4} {'FP':>3} {'P':>7} {'R':>7} {'F1':>7} 多数字帧 全对")
    for vid, s in summary.items():
        print(f"{vid:7} {s['frames']:6d} {s['gt']:5d} {s['tp']:5d} {s['miscls']:4d} {s['missed']:4d} {s['fp']:3d} {s['precision']:7.4f} {s['recall']:7.4f} {s['f1']:7.4f} {s['multi']['gt_frames']:4d} {s['multi']['all_correct_frames']}")
    print("分组:", totals["groups"], "FP 类别:", totals["fp_categories"])
    print("逐类覆盖: 类别 正确帧/不同停机位/视频数/中位宽x高")
    for k in range(10):
        cv = coverage[str(k)]
        print(k, cv["correct_frames_total"], cv["distinct_stops_total"], cv["videos_with_correct"],
              f"{cv['width_px']['median']}x{cv['height_px']['median']}", {v: x["correct_frames"] for v, x in cv["by_video"].items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
