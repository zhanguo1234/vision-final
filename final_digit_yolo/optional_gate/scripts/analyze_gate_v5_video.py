"""统计门框 v5 新视频的逐帧匹配结果（全部可见 GT 与完整可见 GT 两种口径）。"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
PROJ = ROOT / "final_digit_yolo" / "optional_gate"
RAW = ROOT / "_work" / "optional_gate" / "video_raw_v5"
VID = PROJ / "video_v5"
OUT = PROJ / "reports" / "v5"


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


def summarize(records, full_only):
    names = ["gate_left", "gate_center", "gate_right"]
    per_gate = {n: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for n in names}
    per_ch = defaultdict(lambda: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "fp_duplicate": 0, "fp_background": 0, "error_frames": 0})
    fn_vis, fn_clip, fp_kind, fp_conf, matched_iou = Counter(), Counter(), Counter(), [], []
    errs = []
    for r in records:
        ch = r["chapter"]
        all_gts = r["gt_gates"]
        gts = [g for g in all_gts if not g["clipped"] and g["vis_ratio"] >= 0.99] if full_only else all_gts
        dets = r["detections"]
        iou = iou_mat([g["bbox_xyxy"] for g in gts], [d["bbox"] for d in dets])
        m = greedy(iou)
        # 完整门框口径下，被非完整 GT 捕到的检测不算误检。
        m_all = greedy(iou_mat([g["bbox_xyxy"] for g in all_gts], [d["bbox"] for d in dets])) if full_only else m
        had = False
        for gi, g in enumerate(gts):
            per_gate[g["gate_name"]]["gt"] += 1; per_ch[ch]["gt"] += 1
            if gi in m:
                dj, iv = m[gi]
                per_gate[g["gate_name"]]["tp"] += 1; per_ch[ch]["tp"] += 1
                matched_iou.append(iv)
            else:
                per_gate[g["gate_name"]]["fn"] += 1; per_ch[ch]["fn"] += 1
                fn_vis["<0.9" if g["vis_ratio"] < 0.9 else (">=0.99" if g["vis_ratio"] >= 0.99 else "0.9-0.99")] += 1
                fn_clip[bool(g["clipped"])] += 1
                best = float(iou[gi].max()) if iou.shape[1] else 0.0
                errs.append({"chapter": ch, "frame": r["global_frame"], "kind": "missed", "gate": g["gate_name"], "gt_bbox": g["bbox_xyxy"], "vis_ratio": g["vis_ratio"], "clipped": g["clipped"], "best_iou": round(best, 3)})
                had = True
        used = {dj for _, (dj, _) in m_all.items()}
        for dj, d in enumerate(dets):
            if dj in used:
                continue
            per_ch[ch]["fp"] += 1
            best = float(iou[:, dj].max()) if iou.shape[0] else 0.0
            kind = "duplicate" if best >= 0.3 else "background"
            fp_kind[kind] += 1; fp_conf.append(d["conf"]); per_ch[ch][f"fp_{'duplicate' if kind == 'duplicate' else 'background'}"] += 1
            errs.append({"chapter": ch, "frame": r["global_frame"], "kind": f"fp_{kind}", "conf": d["conf"], "pred_bbox": d["bbox"], "best_iou": round(best, 3)})
            had = True
        if had:
            per_ch[ch]["error_frames"] += 1
    gt = sum(v["gt"] for v in per_ch.values()); tp = sum(v["tp"] for v in per_ch.values()); fp = sum(v["fp"] for v in per_ch.values()); fn = sum(v["fn"] for v in per_ch.values())
    p = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    for v in per_ch.values():
        v["precision"] = round(v["tp"] / (v["tp"] + v["fp"]), 5) if v["tp"] + v["fp"] else 0.0
        v["recall"] = round(v["tp"] / (v["tp"] + v["fn"]), 5) if v["tp"] + v["fn"] else 0.0
    return {"gt": gt, "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 5), "recall": round(rc, 5), "f1": round(2 * p * rc / (p + rc), 5) if p + rc else 0.0,
            "per_chapter": dict(per_ch), "per_gate": per_gate, "fn_vis": dict(fn_vis), "fn_clipped": {str(k): v for k, v in fn_clip.items()}, "fp_kind": dict(fp_kind),
            "fp_conf_min_max": [round(min(fp_conf), 4), round(max(fp_conf), 4)] if fp_conf else None, "mean_matched_iou": round(float(np.mean(matched_iou)), 4) if matched_iou else None}, errs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = [json.loads(x) for x in (VID / "inference_records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    gt_rows = {r["frame"]: r for r in (json.loads(x) for x in (OUT / "video_gt_all_v5.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    for r in records:
        r["gt_gates"] = gt_rows[r["global_frame"]]["gates"]
    all_sum, errs_all = summarize(records, full_only=False)
    full_sum, errs_full = summarize(records, full_only=True)
    summary = {"weights": "runs/gate_yolo11n_v5_edge800_e40/weights/best.pt", "imgsz": 800, "conf": 0.35, "iou_nms": 0.5, "match_iou": 0.5,
               "frames": len(records), "fps": 24, "all_gt": all_sum, "full_gt_only": full_sum}
    (OUT / "video_v5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "video_v5_errors_all.json").write_text(json.dumps(errs_all, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("frames", "all_gt", "full_gt_only")}, ensure_ascii=False, indent=1))
    print("all fn_vis", all_sum["fn_vis"], "clipped", all_sum["fn_clipped"], "fp_kind", all_sum["fp_kind"], "fp_conf", all_sum["fp_conf_min_max"])
    print("full fn_vis", full_sum["fn_vis"], "clipped", full_sum["fn_clipped"], "fp_kind", full_sum["fp_kind"], "fp_conf", full_sum["fp_conf_min_max"])
    print("sample errors", json.dumps(errs_all[:6], ensure_ascii=False))

    fps = [e for e in errs_all if e["kind"] == "fp_background"]
    misses = {e["frame"]: e for e in errs_all if e["kind"] == "missed"}
    picks = fps[:6] + [misses[f] for f in (167, 256, 755, 1398, 1565, 1697) if f in misses]
    if picks:
        ch_frames = {r["global_frame"]: r for r in records}
        tw, th = 480, 270
        canvas = Image.new("RGB", (3 * tw, 4 * th), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
        for n, e in enumerate(picks):
            r = ch_frames[e["frame"]]
            img = cv2.imread(str(RAW / r["chapter"] / "frames" / f"{r['chapter_frame']:06d}.jpg"))
            for g in r["gt_gates"]:
                x1, y1, x2, y2 = [int(v) for v in g["bbox_xyxy"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 3)
                cv2.putText(img, g["gate_name"].replace("gate_", ""), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2, cv2.LINE_AA)
            for d in r["detections"]:
                x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 255), 2)
                cv2.putText(img, f"{d['conf']:.2f}", (x1, min(714, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 255), 2, cv2.LINE_AA)
            im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((tw, th))
            canvas.paste(im, ((n % 3) * tw, (n // 3) * th))
            draw.rectangle([(n % 3) * tw, (n // 3) * th, (n % 3) * tw + 250, (n // 3) * th + 22], fill=(0, 0, 0))
            draw.text(((n % 3) * tw + 4, (n // 3) * th + 3), f"{r['chapter']} f{r['global_frame']} {e['kind']}", fill=(255, 255, 255), font=font)
        canvas.save(OUT / "video_v5_error_sheet.jpg", quality=90)


if __name__ == "__main__":
    main()
