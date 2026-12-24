"""逐帧统计 round3 新验收视频的 TP/FP/FN、6/9 混淆，并汇总错误帧。"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
WORK = ROOT / "_work" / "round3_video"
GT = PROJ / "videos" / "round3_new" / "gt"
PRED = PROJ / "videos" / "round3_new" / "inferred_preds"
OUT = PROJ / "reports" / "round3"
VIDS = ["vid_r3_01", "vid_r3_02", "vid_r3_03", "vid_r3_04"]


def iou_mat(gts, dets):
    out = np.zeros((len(gts), len(dets)), dtype=float)
    for i, g in enumerate(gts):
        ga = max(1e-9, (g[2] - g[0]) * (g[3] - g[1]))
        for j, d in enumerate(dets):
            inter = max(0.0, min(g[2], d[2]) - max(g[0], d[0])) * max(0.0, min(g[3], d[3]) - max(g[1], d[1]))
            if inter > 0:
                da = max(1e-9, (d[2] - d[0]) * (d[3] - d[1]))
                out[i, j] = inter / (ga + da - inter)
    return out


def greedy(iou, thr=0.5):
    pairs = sorted(((iou[i, j], i, j) for i in range(iou.shape[0]) for j in range(iou.shape[1]) if iou[i, j] >= thr), key=lambda x: (-x[0], x[1], x[2]))
    ug, ud, m = set(), set(), {}
    for v, i, j in pairs:
        if i in ug or j in ud:
            continue
        ug.add(i); ud.add(j); m[i] = (j, float(v))
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total_gt = total_tp = total_fp = total_fn = 0
    per_class = defaultdict(lambda: {"gt": 0, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0, "missed": 0, "fp_duplicate": 0, "fp_background": 0})
    six_nine = Counter()
    errors, per_video = [], {}
    sheet_frames = []
    for vid in VIDS:
        frames = json.loads((GT / vid / "frames.json").read_text(encoding="utf-8"))
        pdata = json.loads((PRED / vid / "preds.json").read_text(encoding="utf-8"))
        meta = json.loads((GT / vid / "meta.json").read_text(encoding="utf-8"))
        assert len(frames) == len(pdata["frames"])
        v = {"water": meta["water"], "seed": meta["seed"], "frames": len(frames), "gt": 0, "tp": 0, "fp": 0, "fn": 0, "misclassified": 0, "missed": 0, "fp_duplicate": 0, "fp_background": 0, "error_frames": 0, "multi_digit_frames": 0, "six_nine": Counter()}
        for k, fr in enumerate(frames):
            gts = fr["boxes"]
            dets = pdata["frames"][k]["preds"]
            if sum(1 for g in gts if g.get("full")) >= 2:
                v["multi_digit_frames"] += 1
            iou = iou_mat([(g["x1"], g["y1"], g["x2"], g["y2"]) for g in gts], [d["xyxy"] for d in dets])
            m = greedy(iou)
            had_err = False
            for gi, g in enumerate(gts):
                c = int(g["digit"])
                per_class[c]["gt"] += 1; v["gt"] += 1; total_gt += 1
                if gi in m:
                    dj, iv = m[gi]
                    pred = dets[dj]; pc = int(pred["cls"])
                    if pc == c:
                        total_tp += 1; v["tp"] += 1; per_class[c]["tp"] += 1
                    else:
                        total_fn += 1; v["fn"] += 1; v["misclassified"] += 1
                        per_class[c]["fn"] += 1; per_class[c]["misclassified"] += 1
                        six_nine[(c, pc)] += 1
                        errors.append({"video": vid, "frame": k, "kind": "misclassification", "gt_digit": c, "pred_digit": pc, "conf": pred["conf"], "gt_bbox": [g["x1"], g["y1"], g["x2"], g["y2"]], "pred_bbox": pred["xyxy"], "iou": round(iv, 3)})
                        had_err = True
                else:
                    total_fn += 1; v["fn"] += 1; v["missed"] += 1
                    per_class[c]["fn"] += 1; per_class[c]["missed"] += 1
                    six_nine[(c, "missed")] += 1
                    best_iou = float(iou[gi].max()) if iou.shape[1] else 0.0
                    errors.append({"video": vid, "frame": k, "kind": "missed", "gt_digit": c, "best_iou": round(best_iou, 3), "gt_bbox": [g["x1"], g["y1"], g["x2"], g["y2"]]})
                    had_err = True
            used = {dj for _, (dj, _) in m.items()}
            for dj, d in enumerate(dets):
                if dj in used:
                    continue
                pc = int(d["cls"])
                total_fp += 1; v["fp"] += 1; per_class[pc]["fp"] += 1
                best_iou = float(iou[:, dj].max()) if iou.shape[0] else 0.0
                kind = "fp_duplicate" if best_iou >= 0.3 else "fp_background"
                v[kind] += 1; per_class[pc][kind] += 1
                errors.append({"video": vid, "frame": k, "kind": kind, "pred_digit": pc, "conf": d["conf"], "pred_bbox": d["xyxy"], "best_iou": round(best_iou, 3)})
                had_err = True
            if had_err:
                v["error_frames"] += 1
                if len(sheet_frames) < 12:
                    sheet_frames.append((vid, k, gts, dets))
        v["six_nine"] = {f"{a}->{b}": n for (a, b), n in six_nine.items() if a in (6, 9)} if False else {}
        per_video[vid] = v

    # 按来源视频分别统计 6/9 对
    for vid in VIDS:
        c6 = Counter()
        frames = json.loads((GT / vid / "frames.json").read_text(encoding="utf-8"))
        pdata = json.loads((PRED / vid / "preds.json").read_text(encoding="utf-8"))
        for k, fr in enumerate(frames):
            gts = fr["boxes"]; dets = pdata["frames"][k]["preds"]
            m = greedy(iou_mat([(g["x1"], g["y1"], g["x2"], g["y2"]) for g in gts], [d["xyxy"] for d in dets]))
            for gi, g in enumerate(gts):
                if int(g["digit"]) in (6, 9):
                    c6[f"{g['digit']}->{int(dets[m[gi][0]]['cls']) if gi in m else 'missed'}"] += 1
        per_video[vid]["six_nine"] = dict(sorted(c6.items()))

    def stats(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": round(p, 5), "recall": round(r, 5), "f1": round(2 * p * r / (p + r), 5) if p + r else 0.0}

    for vid, v in per_video.items():
        v.update(stats(v["tp"], v["fp"], v["fn"]))
    summary = {
        "weights": "final_digit_yolo/runs/round3_hard_n_640_e40/weights/best.pt", "imgsz": 960, "conf": 0.25, "iou_nms": 0.7,
        "match_iou": 0.5, "gt_rule": "全部采集框（vis>=0.2、裁剪框宽高>=6px）；与 frames.json 逐帧一致", "videos": per_video,
        "total": {"frames": sum(v["frames"] for v in per_video.values()), "gt": total_gt, "tp": total_tp, "fp": total_fp, "fn": total_fn, **stats(total_tp, total_fp, total_fn)},
        "per_class": {str(c): per_class[c] for c in range(10)},
        "six_nine_total": {f"{a}->{b}": n for (a, b), n in six_nine.items() if a in (6, 9)},
        "error_events": len(errors),
    }
    (OUT / "round3_video_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "round3_video_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"total": summary["total"], "six_nine_total": summary["six_nine_total"], "per_video": {k: {kk: vv for kk, vv in v.items() if kk in ("gt", "tp", "fp", "fn", "precision", "recall", "f1", "error_frames", "six_nine")} for k, v in per_video.items()}, "error_events": len(errors)}, ensure_ascii=False, indent=1))

    if sheet_frames:
        tw, th = 480, 270
        cols, rows = 3, 4
        canvas = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
        for n, (vid, k, gts, dets) in enumerate(sheet_frames[: cols * rows]):
            img = cv2.imread(str(WORK / vid / f"{k:05d}.jpg"))
            if img is None:
                raw = next((PROJ / "videos" / "round3_new" / "raw").glob(f"{vid}_*.mp4"))
                cap = cv2.VideoCapture(str(raw))
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                ok, img = cap.read()
                cap.release()
                if not ok:
                    continue
            for g in gts:
                cv2.rectangle(img, (int(g["x1"]), int(g["y1"])), (int(g["x2"]), int(g["y2"])), (0, 220, 0), 3)
                cv2.putText(img, f"GT {g['digit']}", (int(g["x1"]), max(18, int(g["y1"]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)
            for d in dets:
                x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 255), 2)
                cv2.putText(img, f"{d['cls']} {d['conf']:.2f}", (x1, min(714, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 255), 2, cv2.LINE_AA)
            im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((tw, th))
            canvas.paste(im, ((n % cols) * tw, (n // cols) * th))
            draw.rectangle([(n % cols) * tw, (n // cols) * th, (n % cols) * tw + 200, (n // cols) * th + 22], fill=(0, 0, 0))
            draw.text(((n % cols) * tw + 4, (n // cols) * th + 3), f"{vid} frame {k}", fill=(255, 255, 255), font=font)
        canvas.save(OUT / "round3_video_errors_sheet.jpg", quality=90)


if __name__ == "__main__":
    main()
