"""把逐图预测与 YOLO 真值按 IoU 匹配，统计逐类 TP/错分类/漏检/误检，并导出错误裁剪。"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

NAMES = [str(i) for i in range(10)]


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_labels(path, w, h):
    gts = []
    if not path.exists():
        return gts
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, xc, yc, bw, bh = int(p[0]), *map(float, p[1:])
        gts.append({"cls": c, "xyxy": [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]})
    return gts


def tile(img, box, text, tile_w=360, tile_h=280):
    ih, iw = img.shape[:2]
    pad = 80
    x1, y1 = max(0, int(box[0] - pad)), max(0, int(box[1] - pad))
    x2, y2 = min(iw, int(box[2] + pad)), min(ih, int(box[3] + pad))
    crop = img[y1:y2, x1:x2].copy()
    if crop.size == 0:
        crop = np.zeros((tile_h - 34, tile_w, 3), np.uint8)
    scale = min(tile_w / crop.shape[1], (tile_h - 34) / crop.shape[0])
    nw, nh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
    rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((tile_h, tile_w, 3), 32, np.uint8)
    oy = 34 + (tile_h - 34 - nh) // 2
    ox = (tile_w - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    cv2.rectangle(canvas, (0, 0), (tile_w - 1, 33), (20, 20, 20), -1)
    cv2.putText(canvas, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sheet-cols", type=int, default=3)
    ap.add_argument("--sheet-rows", type=int, default=4)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    (outdir / "crops").mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    labels_dir = Path(args.labels)
    images_dir = Path(args.images)

    per = {c: Counter() for c in NAMES}
    overall = Counter()
    confusion = np.zeros((11, 11), dtype=int)
    errors = []
    details = []
    for name, rec in sorted(data["images"].items()):
        w, h = rec["width"], rec["height"]
        gts = load_labels(labels_dir / (Path(name).stem + ".txt"), w, h)
        preds = sorted([p for p in rec["preds"] if p["conf"] >= args.conf], key=lambda p: -p["conf"])
        used_gt = [False] * len(gts)
        pred_info = []
        tp_by_image = 0
        for p in preds:
            ious = [iou_xyxy(p["xyxy"], g["xyxy"]) for g in gts]
            order = sorted(range(len(gts)), key=lambda i: -ious[i])
            chosen = None
            for i in order:
                if not used_gt[i] and ious[i] >= args.iou:
                    chosen = i
                    break
            if chosen is not None:
                used_gt[chosen] = True
                g = gts[chosen]
                if g["cls"] == p["cls"]:
                    per[p["name"]]["tp"] += 1
                    overall["tp"] += 1
                    tp_by_image += 1
                    confusion[g["cls"], p["cls"]] += 1
                    pred_info.append({**p, "status": "tp", "iou": round(ious[chosen], 4), "gt_cls": g["cls"]})
                else:
                    per[p["name"]]["wrong_class_fp"] += 1
                    overall["wrong_class_fp"] += 1
                    per[NAMES[g["cls"]]]["misclassified"] += 1
                    overall["misclassified"] += 1
                    confusion[g["cls"], p["cls"]] += 1
                    pred_info.append({**p, "status": "wrong_class", "iou": round(ious[chosen], 4), "gt_cls": g["cls"]})
                    errors.append({"type": "misclassification", "image": name, "gt_cls": g["cls"], "gt_box": [round(v, 1) for v in g["xyxy"]],
                                   "pred_cls": p["cls"], "pred_box": p["xyxy"], "conf": p["conf"], "iou": round(ious[chosen], 4)})
            else:
                best_i = int(np.argmax(ious)) if ious else -1
                best_iou = ious[best_i] if ious else 0.0
                overlaps_used = any(used_gt[i] and ious[i] >= args.iou for i in range(len(gts)))
                if overlaps_used:
                    kind = "duplicate"
                elif best_iou >= 0.1:
                    kind = "low_iou"
                else:
                    kind = "background"
                per[p["name"]]["fp_" + kind] += 1
                overall["fp_" + kind] += 1
                confusion[10, p["cls"]] += 1
                pred_info.append({**p, "status": "fp_" + kind, "best_iou": round(best_iou, 4),
                                  "best_gt_cls": gts[best_i]["cls"] if best_i >= 0 else None})
                errors.append({"type": "false_positive", "image": name, "pred_cls": p["cls"], "pred_box": p["xyxy"], "conf": p["conf"],
                               "fp_kind": kind, "best_iou": round(best_iou, 4), "best_gt_cls": gts[best_i]["cls"] if best_i >= 0 else None})
        for gi, g in enumerate(gts):
            per[NAMES[g["cls"]]]["gt"] += 1
            overall["gt"] += 1
            if used_gt[gi]:
                continue
            ious = [iou_xyxy(g["xyxy"], p["xyxy"]) for p in preds]
            bi = int(np.argmax(ious)) if ious else -1
            best_iou = ious[bi] if ious else 0.0
            if best_iou >= args.iou:
                reason = "conflict"
            elif best_iou >= 0.1:
                reason = "low_iou"
            else:
                reason = "no_prediction"
            per[NAMES[g["cls"]]]["missed"] += 1
            per[NAMES[g["cls"]]]["missed_" + reason] += 1
            overall["missed"] += 1
            confusion[g["cls"], 10] += 1
            errors.append({"type": "missed", "image": name, "gt_cls": g["cls"], "gt_box": [round(v, 1) for v in g["xyxy"]],
                           "best_iou": round(best_iou, 4), "best_pred_cls": preds[bi]["name"] if bi >= 0 else None,
                           "best_conf": preds[bi]["conf"] if bi >= 0 else None, "miss_reason": reason})
        for p in preds:
            per[p["name"]]["pred"] += 1
            overall["pred"] += 1
        details.append({"image": name, "gt": len(gts), "pred": len(preds), "tp": tp_by_image, "preds": pred_info})

    rows = []
    for c in NAMES:
        q = per[c]
        tp = q["tp"]
        fp = q["wrong_class_fp"] + q["fp_duplicate"] + q["fp_low_iou"] + q["fp_background"]
        fn = q["misclassified"] + q["missed"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"class": c, "gt": q["gt"], "pred": q["pred"], "tp": tp, "fp": fp, "fn": fn,
                     "misclassified": q["misclassified"], "missed": q["missed"],
                     "fp_wrong_class": q["wrong_class_fp"], "fp_duplicate": q["fp_duplicate"],
                     "fp_low_iou": q["fp_low_iou"], "fp_background": q["fp_background"],
                     "missed_no_prediction": q["missed_no_prediction"], "missed_low_iou": q["missed_low_iou"],
                     "missed_conflict": q["missed_conflict"],
                     "precision": round(p, 5), "recall": round(r, 5),
                     "f1": round(2 * p * r / (p + r), 5) if p + r else 0.0})
    tp, fp, fn = overall["tp"], overall["fp_duplicate"] + overall["fp_low_iou"] + overall["fp_background"] + overall["wrong_class_fp"], overall["misclassified"] + overall["missed"]
    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0
    confusion_out = {"labels": NAMES + ["background"], "matrix": confusion.tolist()}
    summary = {"weights": data["weights"], "split": data["split"], "imgsz": data["imgsz"], "pred_conf": data["conf"],
               "conf_threshold": args.conf, "iou_match_threshold": args.iou, "iou_nms": data["iou_nms"],
               "images": len(data["images"]), "gt": overall["gt"], "pred": overall["pred"], "tp": tp,
               "fp": fp, "fn": fn, "misclassified": overall["misclassified"], "missed": overall["missed"],
               "fp_wrong_class": overall["wrong_class_fp"], "fp_duplicate": overall["fp_duplicate"],
               "fp_low_iou": overall["fp_low_iou"], "fp_background": overall["fp_background"],
               "precision": round(micro_p, 5), "recall": round(micro_r, 5),
               "f1": round(2 * micro_p * micro_r / (micro_p + micro_r), 5) if micro_p + micro_r else 0.0,
               "per_class": rows, "confusion_matrix": confusion_out,
               "six_nine": {f"{g}->{p}": int(confusion[g, p]) for g in (6, 9) for p in range(11) if confusion[g, p] > 0},
               "n_errors": len(errors)}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (outdir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1), encoding="utf-8")
    (outdir / "details.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(outdir / "per_class.csv", "w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    with open(outdir / "confusion_matrix.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["gt\\pred"] + NAMES + ["background"])
        for i, lab in enumerate(NAMES + ["background"]):
            w.writerow([lab] + list(map(int, confusion[i])))
    # 混淆矩阵图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(11)); ax.set_xticklabels(NAMES + ["bg"]); ax.set_yticks(range(11)); ax.set_yticklabels(NAMES + ["bg"])
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    ax.set_title(f"Confusion matrix  conf={args.conf}  IoU={args.iou}  {args.tag}")
    for i in range(11):
        for j in range(11):
            v = int(confusion[i, j])
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color="white" if v > confusion.max() * 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(outdir / "confusion_matrix_matching.png", dpi=150)
    plt.close(fig)

    # 错误裁剪图：标注原框（绿=GT，红=预测）再裁剪
    def render(err, idx):
        img = cv2.imread(str(images_dir / err["image"]))
        if img is None:
            return None
        if err["type"] == "false_positive":
            box = err["pred_box"]
            txt = f"FP cls{err['pred_cls']} conf={err['conf']:.2f} {err['fp_kind']} iou={err['best_iou']:.2f}"
        else:
            box = err["gt_box"]
            if err["type"] == "misclassification":
                txt = f"GT{err['gt_cls']}->pred{err['pred_cls']} conf={err['conf']:.2f} iou={err['iou']:.2f}"
            else:
                txt = f"MISS GT{err['gt_cls']} best_iou={err['best_iou']:.2f} {err['miss_reason']}"
        # 在原图上画所有框以便对照
        for g in load_labels(labels_dir / (Path(err["image"]).stem + ".txt"), img.shape[1], img.shape[0]):
            x1, y1, x2, y2 = [int(v) for v in g["xyxy"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        rec = data["images"][err["image"]]
        for p in rec["preds"]:
            if p["conf"] < args.conf:
                continue
            x1, y1, x2, y2 = [int(v) for v in p["xyxy"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        return tile(img, box, txt)

    tiles = []
    for i, err in enumerate(errors):
        t = render(err, i)
        if t is not None:
            fn = f"crops/{i:03d}_{err['type']}.jpg"
            cv2.imwrite(str(outdir / fn), t)
            err["crop"] = fn
            tiles.append(t)
    cols, rowsn = args.sheet_cols, args.sheet_rows
    per_sheet = cols * rowsn
    for si in range((len(tiles) + per_sheet - 1) // per_sheet):
        chunk = tiles[si * per_sheet:(si + 1) * per_sheet]
        sheet = np.full((rowsn * 280, cols * 360, 3), 32, np.uint8)
        for k, t in enumerate(chunk):
            r, c = divmod(k, cols)
            sheet[r * 280:(r + 1) * 280, c * 360:(c + 1) * 360] = t
        cv2.imwrite(str(outdir / f"error_sheet_{si + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (outdir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["images", "gt", "pred", "tp", "fp", "fn", "misclassified", "missed", "precision", "recall", "f1", "six_nine", "n_errors"]}, ensure_ascii=False))
    for r in rows:
        print(f"{r['class']}: gt={r['gt']} tp={r['tp']} P={r['precision']:.3f} R={r['recall']:.3f} miscls={r['misclassified']} missed={r['missed']} fp={r['fp']} (wrong={r['fp_wrong_class']},dup={r['fp_duplicate']},lowiou={r['fp_low_iou']},bg={r['fp_background']})")
    print("errors:", len(errors), "sheets:", (len(tiles) + per_sheet - 1) // per_sheet)


if __name__ == "__main__":
    main()
