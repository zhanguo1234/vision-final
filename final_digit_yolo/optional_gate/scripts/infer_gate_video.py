"""对独立采集的三章完整录像逐帧推理并绘制：类别/置信度/框、中心坐标、估计深度与水平角。"""
import argparse
import json
import math
import os
import shutil
import subprocess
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

FFMPEG = r"D:\ffmpeg\bin\ffmpeg.exe"
FX = 640 / math.tan(40 * math.pi / 180)
GATE_OUTER_WIDTH_M = 1.556  # 红管外沿全宽含两侧接头；几何框标的是同一外沿
COLORS = [(0, 235, 255), (110, 255, 90), (255, 170, 60), (255, 120, 255)]


def draw_frame(img, dets, hud):
    out = img.copy()
    for i, d in enumerate(dets):
        color = COLORS[i % len(COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        uc, vc = int(round(d["u_center"])), int(round(d["v_center"]))
        cv2.circle(out, (uc, vc), 4, color, -1, cv2.LINE_AA)
        text = f"gate {d['conf']:.2f} | Z={d['depth_m']:.2f}m | theta={d['theta_deg']:+.1f}deg | center=({uc},{vc})"
        scale, thick = 0.55, 1
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ly = y1 - 8
        if ly - th - 6 < 0:
            ly = min(719 - 4, y2 + th + 8)
        lx = max(2, min(1278 - tw - 10, x1))
        cv2.rectangle(out, (lx, ly - th - 8), (lx + tw + 8, ly + base + 2), (18, 24, 26), -1)
        cv2.rectangle(out, (lx, ly - th - 8), (lx + tw + 8, ly + base + 2), color, 1, cv2.LINE_AA)
        cv2.putText(out, text, (lx + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    # 顶部信息条半透明，尽量不挡门框
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (1280, 84), (10, 16, 18), -1)
    out = cv2.addWeighted(overlay, 0.62, out, 0.38, 0)
    cv2.putText(out, hud[0], (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 235, 255), 1, cv2.LINE_AA)
    cv2.putText(out, hud[1], (14, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 245, 240), 1, cv2.LINE_AA)
    cv2.putText(out, hud[2], (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 225, 230), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PROJ / "runs" / "gate_yolo11n_v4_clean" / "weights" / "best.pt"))
    ap.add_argument("--raw", default=str(ROOT / "_work" / "optional_gate" / "video_raw_v2"))
    ap.add_argument("--out", default=str(PROJ / "video"))
    ap.add_argument("--frames", default=str(ROOT / "_work" / "optional_gate" / "video_annot_v2" / "frames"))
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--conf", type=float, default=0.35)  # 只由验证集扫描确定
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    raw, out, frames = Path(args.raw), Path(args.out), Path(args.frames)
    out.mkdir(parents=True, exist_ok=True)
    frames.mkdir(parents=True, exist_ok=True)
    for f in frames.glob("*.jpg"):
        f.unlink()
    summary = json.loads((raw / "video_summary.json").read_text(encoding="utf-8"))
    model = YOLO(args.weights)
    rec_path = out / "inference_records.jsonl"
    if rec_path.exists():
        rec_path.unlink()
    chapter_meta = [("01_clear", "clear"), ("02_training", "training"), ("03_overcast", "overcast")]
    gidx = 0
    t0 = time.time()
    with rec_path.open("w", encoding="utf-8") as rec:
        for ci, (cid, cname) in enumerate(chapter_meta, start=1):
            frame_files = sorted((raw / cid / "frames").glob("*.jpg"))
            gt_lines = [json.loads(x) for x in (raw / cid / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            assert len(frame_files) == len(gt_lines), (cid, len(frame_files), len(gt_lines))
            for i, (fp, gt) in enumerate(zip(frame_files, gt_lines)):
                img = cv2.imread(str(fp))
                assert img is not None and img.shape[:2] == (720, 1280), fp
                r = model.predict(source=img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False, max_det=20)[0]
                dets = []
                xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4), np.float32)
                confs = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0,), np.float32)
                clss = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None and len(r.boxes) else np.zeros((0,), int)
                for b, cf, cl in zip(xyxy, confs, clss):
                    if cl != 0:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in b]
                    w = max(1.0, x2 - x1)
                    uc, vc = (x1 + x2) / 2, (y1 + y2) / 2
                    dets.append({
                        "conf": round(float(cf), 4), "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "u_center": round(uc, 2), "v_center": round(vc, 2),
                        "depth_m": round(FX * GATE_OUTER_WIDTH_M / w, 3),
                        "theta_deg": round(math.degrees(math.atan2(uc - 640, FX)), 2),
                    })
                hud = [
                    "OPTIONAL GATE TASK - full inference video (separate capture session; never used in training)",
                    f"Ch {ci}/3: {cname} | frame {i + 1:04d}/{len(frame_files)} | 24 fps | YOLO11n imgsz={args.imgsz} conf={args.conf:.2f} IoU={args.iou:.2f}",
                    f"gate: class + conf | Z=fx*{GATE_OUTER_WIDTH_M}/w (near-frontal approx) | theta=atan((u-640)/fx) | fx={FX:.2f}px | center=(u,v)",
                ]
                annotated = draw_frame(img, dets, hud)
                cv2.imwrite(str(frames / f"{gidx:06d}.jpg"), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                rec.write(json.dumps({"global_frame": gidx, "chapter": cid, "chapter_frame": i, "time_s": round(gidx / summary["fps"], 3), "fps": summary["fps"], "water": cname, "detections": dets, "gt_gates": gt["gates"]}, ensure_ascii=False) + "\n")
                gidx += 1
                if gidx % 100 == 0:
                    print(f"  inferred {gidx} frames, {time.time() - t0:.1f}s", flush=True)
    print(f"inferred {gidx} frames in {time.time() - t0:.1f}s; encoding", flush=True)
    video_path = out / "gate_full_inference_24fps.mp4"
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(summary["fps"]), "-i", str(frames / "%06d.jpg"),
           "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(summary["fps"]), "-movflags", "+faststart", str(video_path)]
    subprocess.run(cmd, check=True)
    shutil.copyfile(raw / "video_summary.json", out / "recording_summary.json")
    meta = {"weights": str(Path(args.weights).resolve()), "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "fps": summary["fps"], "frames": gidx, "width": 1280, "height": 720, "fx_px": round(FX, 3), "assumed_gate_outer_width_m": GATE_OUTER_WIDTH_M, "depth_formula": "Z = fx * 1.556 / bbox_width_px (near-frontal approximation)", "theta_formula": "theta = atan((u_center - 640) / fx) in degrees", "video": str(video_path)}
    (out / "inference_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("video:", video_path, video_path.stat().st_size, "bytes")
    (out / "encode_command.txt").write_text(" ".join(cmd), encoding="utf-8")


if __name__ == "__main__":
    main()
