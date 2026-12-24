"""从完整推理帧挑出展示拼图和错误拼图；不改动推理记录。"""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PROJ = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "_work" / "optional_gate" / "video_annot_v2" / "frames"
OUT = PROJ / "reports"
POSTERS = OUT / "posters"
POSTERS.mkdir(parents=True, exist_ok=True)
W, H = 640, 360


def full_gates(r):
    out = []
    for g in r["gt_gates"]:
        x1, y1, x2, y2 = g["bbox_xyxy"]
        if (not g.get("clipped", False)) and x1 >= 2 and y1 >= 2 and x2 <= 1278 and y2 <= 718 and g["vis_ratio"] >= 0.80:
            out.append(g)
    return out


def read(path):
    return cv2.imread(str(path))


def grid(items, cols, out_path, title):
    """items: [(global_frame, caption)]；每格 640x360，图下 26px 说明条。"""
    rows = (len(items) + cols - 1) // cols
    pad, top, cap = 10, 44, 40
    canvas = np.full((top + rows * (H + cap) + pad, pad + cols * (W + pad), 3), 240, np.uint8)
    cv2.putText(canvas, title, (pad, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    for k, (gf, caption) in enumerate(items):
        im = read(FRAMES / f"{gf:06d}.jpg")
        if im is None:
            im = np.zeros((H, W, 3), np.uint8)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        y = top + (k // cols) * (H + cap)
        x = pad + (k % cols) * (W + pad)
        canvas[y:y + H, x:x + W] = im
        for j, line in enumerate(caption.split("\n")[:2]):
            cv2.putText(canvas, line, (x + 2, y + H + 16 + j * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print("wrote", out_path)


def main():
    recs = [json.loads(x) for x in (PROJ / "video" / "inference_records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(recs) == 1728, len(recs)
    by_ch = defaultdict(list)
    for r in recs:
        by_ch[r["chapter"]].append(r)
    errs = json.loads((OUT / "video_all_gates_errors.json").read_text(encoding="utf-8")) if (OUT / "video_all_gates_errors.json").exists() else []
    err_by_ch = defaultdict(list)
    for e in errs:
        err_by_ch[e["chapter"]].append(e)

    rows = []  # 每行 [(frame, caption) x 3]
    meta = []
    chapter_names = {"01_clear": "01 clear", "02_training": "02 training", "03_overcast": "03 overcast"}
    picks = {}
    for ch in ["01_clear", "02_training", "03_overcast"]:
        rs = by_ch[ch]
        full = [(r, full_gates(r)) for r in rs]
        wide = max(full, key=lambda x: (len(x[1]), -x[0]["global_frame"]))
        used = {wide[0]["global_frame"]}
        near_pool = [(min(g["depth"] for g in fg), r) for r, fg in full if fg]
        near = min(near_pool, key=lambda x: (x[0], x[1]["global_frame"]))
        used.add(near[1]["global_frame"])
        far_pool = [(max(g["depth"] for g in fg), r) for r, fg in full if fg]
        far = max([p for p in far_pool if p[1]["global_frame"] not in used] or far_pool, key=lambda x: (x[0], -x[1]["global_frame"]))
        used.add(far[1]["global_frame"])
        multi = [r for r, fg in full if len(fg) >= 3 and r["global_frame"] not in used]
        if multi:
            multi_r = multi[len(multi) // 2]
            multi_note = f"3 gates in frame, frame {multi_r['chapter_frame']}"
        else:
            multi_r = max(full, key=lambda x: (len(x[1]), -x[0]["global_frame"]))[0]
            multi_note = "widest view"
        picks[ch] = [wide[0], near[1], far[1], multi_r]
        for r, kind in zip(picks[ch], ["wide", "near", "far", "multi"]):
            if kind == "wide":
                cap = f"{chapter_names[ch]} | widest: {len(full_gates(r))} full gates"
            elif kind == "near":
                g = min(full_gates(r), key=lambda g: g["depth"])
                cap = f"{chapter_names[ch]} | nearest {g['gate_name']} GT {g['depth']:.2f} m"
            elif kind == "far":
                g = max(full_gates(r), key=lambda g: g["depth"])
                cap = f"{chapter_names[ch]} | farthest {g['gate_name']} GT {g['depth']:.2f} m"
            else:
                cap = f"{chapter_names[ch]} | {multi_note}"
            meta.append({"chapter": ch, "kind": kind, "global_frame": r["global_frame"], "chapter_frame": r["chapter_frame"], "caption": cap})
    # 3 列（章节）× 4 行（wide/near/far/multi）
    items = []
    for row_i in range(4):
        for ch in ["01_clear", "02_training", "03_overcast"]:
            r = picks[ch][row_i]
            meta_row = meta[["01_clear", "02_training", "03_overcast"].index(ch) * 4 + row_i]
            items.append((r["global_frame"], meta_row["caption"]))
    grid(items, 3, OUT / "video_poster_sheet.jpg", "Gate inference - full video stills (640x360 from annotated 1280x720 frames)")
    (OUT / "poster_frames.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in meta:
        r = next(x for x in recs if x["global_frame"] == m["global_frame"])
        dst = POSTERS / f"{m['chapter']}_{m['kind']}_f{m['chapter_frame']:03d}.jpg"
        cv2.imwrite(str(dst), read(FRAMES / f"{m['global_frame']:06d}.jpg"), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 错误拼图：全可见门协议下的漏检/背景误检，按全局帧去重均匀取最多 12 张
    if errs:
        uniq = {}
        for e in errs:
            uniq.setdefault(e["global_frame"], []).append(e)
        frames_sorted = sorted(uniq)
        if len(frames_sorted) > 12:
            idx = np.linspace(0, len(frames_sorted) - 1, 12).round().astype(int)
            frames_sorted = [frames_sorted[i] for i in idx]
        eitems = []
        for gf in frames_sorted:
            es = uniq[gf]
            r = next(x for x in recs if x["global_frame"] == gf)
            kinds = []
            for e in es[:3]:
                if e["issue"] == "missed_visible_gate":
                    kinds.append(f"miss {e['gate_name']} vis={e['vis_ratio']:.2f} {e['depth']:.1f}m")
                else:
                    kinds.append(f"FP {e['conf']:.2f}")
            cap = f"frame {gf} | {r['chapter']} f{r['chapter_frame']} | " + ", ".join(kinds)
            eitems.append((gf, cap))
        grid(eitems, 3, OUT / "video_errors_sheet.jpg", f"Gate errors on all-visible-gate GT: {len(errs)} events on {len(uniq)} frames (mostly partially visible/occluded)")
    else:
        print("no video errors; no error sheet")


if __name__ == "__main__":
    main()
