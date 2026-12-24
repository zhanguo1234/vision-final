"""对 5 段未参与训练的原始视频逐帧推理、绘制并编码为 H.264 MP4，同时保存逐帧检测结果。"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
CACHE = ROOT / "cache"
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE / "ultralytics_config"))
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))

from ultralytics import YOLO, settings  # noqa: E402

settings.update({"datasets_dir": str(ROOT), "weights_dir": str(CACHE / "weights"), "runs_dir": str(PROJ / "runs")})
FFMPEG = r"D:\ffmpeg\bin\ffmpeg.exe"
W, H, FPS = 1280, 720, 30
# 固定高对比 BGR 调色板，同一数字在所有视频中颜色一致。
COLORS = [(20, 40, 235), (30, 170, 250), (40, 200, 40), (240, 190, 20), (230, 80, 200),
          (40, 190, 235), (30, 90, 250), (200, 220, 40), (200, 80, 80), (255, 120, 40)]
GT_NAMES = ["vid_01", "vid_02", "vid_03", "vid_04", "vid_05"]


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def place_label(x1, y1, x2, y2, tw, th, obstacles):
    pad_x, pad_y = 6, 4
    bw, bh = tw + pad_x, th + pad_y
    cands = [
        (x1, y1 - bh - 2),
        (x1, y2 + 2),
        (x2 + 3, y1),
        (x1 - bw - 3, y1),
        (x2 - bw, y2 + 2),
    ]
    for cx, cy in cands:
        r = (cx, cy, cx + bw, cy + bh)
        if cx < 0 or cy < 0 or cx + bw > W or cy + bh > H:
            continue
        if any(inter(r, o) > 0 for o in obstacles):
            continue
        return int(cx), int(cy)
    # 都冲突时放到框上方并夹在画面内；顶边目标宁可稍压背景边缘，也不遮数字。
    cx = min(max(0, int(x1)), W - bw)
    cy = int(y1 - bh - 2)
    if cy < 0:
        cy = min(max(0, int(y2 + 2)), H - bh)
    return cx, cy


def draw(frame, preds, gt_full):
    boxes = [(p["xyxy"], p["cls"], p["conf"]) for p in preds]
    obstacles = [(p["xyxy"][0] - 1, p["xyxy"][1] - 1, p["xyxy"][2] + 1, p["xyxy"][3] + 1) for p in preds]
    obstacles += [(g["x1"], g["y1"], g["x2"], g["y2"]) for g in gt_full]
    for (x1, y1, x2, y2), cls, conf in sorted(boxes, key=lambda b: (b[0][1], b[0][0])):
        color = COLORS[cls % len(COLORS)]
        thick = 2 if max(x2 - x1, y2 - y1) >= 30 else 1
        cv2.rectangle(frame, (int(round(x1)) - 1, int(round(y1)) - 1), (int(round(x2)) + 1, int(round(y2)) + 1), color, thick, cv2.LINE_AA)
    for (x1, y1, x2, y2), cls, conf in boxes:
        color = COLORS[cls % len(COLORS)]
        text = f"{cls} {conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, th = 0.55, 1
        (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
        cx, cy = place_label(x1, y1, x2, y2, tw, tht, obstacles)
        cv2.rectangle(frame, (cx, cy), (cx + tw + 6, cy + tht + 4), color, -1, cv2.LINE_AA)
        cv2.putText(frame, text, (cx + 3, cy + tht + 2), font, scale, (15, 15, 15), th, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--out-dir", default=str(PROJ / "videos" / "inference_final"))
    ap.add_argument("--work-dir", default=str(ROOT / "_work" / "video_infer"))
    ap.add_argument("--frames-dir", default=str(PROJ / "videos" / "gt"))
    ap.add_argument("--raw-dir", default=str(PROJ / "videos" / "raw"))
    ap.add_argument("--gt-names", default=",".join(GT_NAMES))
    ap.add_argument("--only", default="")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    only = [s for s in args.only.split(",") if s]
    gt_names = [s for s in args.gt_names.split(",") if s]
    summary = {"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf, "iou_nms": args.iou, "videos": {}}
    for vid in gt_names:
        if only and vid not in only:
            continue
        meta = json.loads((Path(args.frames_dir) / vid / "meta.json").read_text(encoding="utf-8"))
        frames_gt = json.loads((Path(args.frames_dir) / vid / "frames.json").read_text(encoding="utf-8"))
        raw = Path(args.raw_dir) / Path(meta["rawMp4"]).name
        cap = cv2.VideoCapture(str(raw))
        if not cap.isOpened():
            raise SystemExit(f"无法打开原始视频 {raw}")
        vw, vh, vfps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
        if (vw, vh) != (W, H) or abs(vfps - FPS) > 0.1:
            raise SystemExit(f"{raw.name} 规格异常: {vw}x{vh} @ {vfps}")
        limit = args.max_frames or len(frames_gt)
        seg_work = work_dir / vid
        seg_work.mkdir(parents=True, exist_ok=True)
        out_name = f"{vid}_{meta['name']}.mp4"
        out_path = out_dir / out_name
        enc = subprocess.Popen([
            FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-r", str(FPS), str(out_path)], stdin=subprocess.PIPE)
        preds_all, frames_with = [], []
        t0 = time.time()
        for idx in range(limit):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"{vid} 第 {idx} 帧读取失败")
            gt = frames_gt[idx]["boxes"] if idx < len(frames_gt) else []
            gt_full = [g for g in gt if g.get("full", True)]
            t1 = time.time()
            r = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=100, device=0, verbose=False, save=False)[0]
            inf_ms = (time.time() - t1) * 1000
            preds = [{"xyxy": [round(float(v), 2) for v in b.xyxy[0].tolist()], "cls": int(b.cls[0]), "conf": round(float(b.conf[0]), 4)} for b in r.boxes]
            preds_all.append({"frame": idx, "phase": frames_gt[idx].get("phase"), "stop": frames_gt[idx].get("stop"), "gt": gt, "preds": preds, "infer_ms": round(inf_ms, 1)})
            draw(frame, preds, gt_full)
            enc.stdin.write(frame.tobytes())
            if idx % 60 == 0:
                print(f"{vid} {idx + 1}/{limit} frames, {len(preds)} preds, last {inf_ms:.0f}ms", flush=True)
        cap.release()
        enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise SystemExit(f"ffmpeg 编码失败 rc={rc} {vid}")
        det_preds = [{"frame": x["frame"], "phase": x["phase"], "stop": x["stop"], "gt": [g for g in x["gt"] if g.get("full", True)], "preds": x["preds"]} for x in preds_all]
        (seg_work / "preds.json").write_text(json.dumps({"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf, "iou_nms": args.iou, "frames": det_preds}, ensure_ascii=False), encoding="utf-8")
        elapsed = time.time() - t0
        c = cv2.VideoCapture(str(out_path))
        n_out = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        out_fps = c.get(cv2.CAP_PROP_FPS)
        ow, oh = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
        c.release()
        info = {"raw": str(raw), "output": str(out_path), "name": meta["name"], "water": meta["water"], "frames_in": limit, "frames_out": n_out,
                "fps": out_fps, "size": [ow, oh], "seconds": round(elapsed, 1), "avg_fps": round(limit / max(elapsed, 1e-6), 2),
                "avg_infer_ms": round(sum(x["infer_ms"] for x in preds_all) / max(len(preds_all), 1), 2),
                "pred_boxes_total": sum(len(x["preds"]) for x in preds_all)}
        summary["videos"][vid] = info
        print("DONE", vid, json.dumps(info, ensure_ascii=False), flush=True)
    (work_dir / "infer_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", work_dir / "infer_summary.json")


if __name__ == "__main__":
    main()
