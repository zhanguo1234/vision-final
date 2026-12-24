"""校验 final_digit 数据集、写出 data.yaml、统计与划分清单。"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
DATA = PROJ / "data" / "final_digit"
REPORTS = PROJ / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
SPLITS = ["train", "val", "test"]


def dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def main():
    manifest = json.loads((DATA / "caption_manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    by_id = {f["id"]: f for f in frames}
    errors = []
    counts = {s: {"images": 0, "boxes": 0, "classes": Counter(), "multi_frames": 0, "sessions": Counter()} for s in SPLITS}
    sizes = defaultdict(list)
    for split in SPLITS:
        img_paths = sorted((DATA / "images" / split).glob("*.jpg"))
        lbl_paths = sorted((DATA / "labels" / split).glob("*.txt"))
        if [p.stem for p in img_paths] != [p.stem for p in lbl_paths]:
            errors.append(f"{split}: 图片与标签文件名不是一一对应")
        for ip in img_paths:
            f = by_id.get(ip.stem)
            if f is None or f["split"] != split:
                errors.append(f"{ip.name}: 不在 manifest 或 split 不符")
                continue
            with Image.open(ip) as im:
                if im.size != (1280, 720):
                    errors.append(f"{ip.name}: 尺寸 {im.size}")
            lines = [l.split() for l in (DATA / "labels" / split / (ip.stem + ".txt")).read_text().strip().splitlines() if l.strip()]
            if len(lines) != len(f["boxes"]):
                errors.append(f"{ip.name}: 标签数与 manifest 不一致")
            counts[split]["images"] += 1
            counts[split]["sessions"][f["session"]] += 1
            if len(lines) >= 2:
                counts[split]["multi_frames"] += 1
            for parts in lines:
                if len(parts) != 5:
                    errors.append(f"{ip.name}: 标签格式错误 {parts}")
                    continue
                cls = int(parts[0]); cx, cy, w, h = map(float, parts[1:])
                if not (0 <= cls <= 9):
                    errors.append(f"{ip.name}: 类别越界 {cls}")
                if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1):
                    errors.append(f"{ip.name}: 坐标越界")
                x1, y1, x2, y2 = (cx - w / 2) * 1280, (cy - h / 2) * 720, (cx + w / 2) * 1280, (cy + h / 2) * 720
                if x1 < 0 or y1 < 0 or x2 > 1280 or y2 > 720:
                    errors.append(f"{ip.name}: 框超出画面 {x1,y1,x2,y2}")
                counts[split]["boxes"] += 1
                counts[split]["classes"][cls] += 1
                sizes[cls].append((w * 1280, h * 720))
    if errors:
        raise SystemExit("数据校验失败:\n" + "\n".join(errors[:30]))

    # 文件名唯一、内容哈希唯一；dHash 检查跨集合近重复
    all_imgs = [(s, p) for s in SPLITS for p in sorted((DATA / "images" / s).glob("*.jpg"))]
    sha = defaultdict(list)
    for s, p in all_imgs:
        sha[hashlib.sha256(p.read_bytes()).hexdigest()].append((s, p.stem))
    sha_dups = [v for v in sha.values() if len(v) > 1]
    hashes = [(s, p.stem, dhash(p)) for s, p in all_imgs]
    near = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = bin(hashes[i][2] ^ hashes[j][2]).count("1")
            if d <= 4:
                near.append({"a": [hashes[i][0], hashes[i][1]], "b": [hashes[j][0], hashes[j][1]], "hamming": d})

    # 类别/集合/会话统计
    stats = {"totals": {"images": sum(v["images"] for v in counts.values()), "boxes": sum(v["boxes"] for v in counts.values())}, "splits": {}, "sessions": {}, "box_size_px": {}, "duplicates": {"sha256": sha_dups, "near_dhash_le4": near}}
    print("=== 数据集概况 ===")
    print("images", stats["totals"]["images"], "boxes", stats["totals"]["boxes"])
    for s in SPLITS:
        cls = {str(k): counts[s]["classes"].get(k, 0) for k in range(10)}
        stats["splits"][s] = {"images": counts[s]["images"], "boxes": counts[s]["boxes"], "multi_digit_frames": counts[s]["multi_frames"], "per_class": cls, "sessions": dict(counts[s]["sessions"])}
        print(s, "images", counts[s]["images"], "boxes", counts[s]["boxes"], "multi", counts[s]["multi_frames"], "per_class", cls)
    for c in range(10):
        arr = np.array(sizes[c])
        stats["box_size_px"][str(c)] = {"count": len(arr), "w_min_median_max": [round(float(x), 1) for x in (arr[:, 0].min(), np.median(arr[:, 0]), arr[:, 0].max())], "h_min_median_max": [round(float(x), 1) for x in (arr[:, 1].min(), np.median(arr[:, 1]), arr[:, 1].max())]}
        print("class", c, "n", len(arr), "w", stats["box_size_px"][str(c)]["w_min_median_max"], "h", stats["box_size_px"][str(c)]["h_min_median_max"])
    for f in frames:
        st = stats["sessions"].setdefault(f["session"], {"split": f["split"], "water": f["water"], "order": f["order"], "images": 0, "boxes": 0, "per_class": Counter()})
        st["images"] += 1
        for b in f["boxes"]:
            st["boxes"] += 1
            st["per_class"][b["cls"]] += 1
    for st in stats["sessions"].values():
        st["per_class"] = {str(k): st["per_class"].get(k, 0) for k in range(10)}
    stats["duplicates"]["sha256_count"] = len(sha_dups)
    stats["duplicates"]["near_count"] = len(near)
    (REPORTS / "dhash_near_pairs.json").write_text(json.dumps(near, ensure_ascii=False, indent=1), encoding="utf-8")
    print("sha256 duplicate groups:", len(sha_dups), "near pairs(dhash<=4):", len(near), "cross-split near:", sum(1 for x in near if x["a"][0] != x["b"][0]))
    (REPORTS / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(DATA / "data.yaml", "w", encoding="utf-8") as fh:
        fh.write("path: C:/Users/fgz/Desktop/rbwokd/final_digit_yolo/data/final_digit\n")
        for s in SPLITS:
            fh.write(f"{s}: images/{s}\n")
        fh.write("nc: 10\nnames:\n")
        for k in range(10):
            fh.write(f"  - '{k}'\n")
    split_dir = PROJ / "splits"
    split_dir.mkdir(exist_ok=True)
    for s in SPLITS:
        (split_dir / f"{s}.txt").write_text("\n".join(sorted(f["id"] for f in frames if f["split"] == s)) + "\n", encoding="utf-8")
    with open(split_dir / "manifest.csv", "w", encoding="utf-8-sig") as fh:
        fh.write("id,split,session,water,shot,target_digit,n_boxes,classes\n")
        for fr in frames:
            fh.write(f"{fr['id']},{fr['split']},{fr['session']},{fr['water']},{fr['shot']},{fr['target']},{len(fr['boxes'])},{' '.join(str(b['cls']) for b in fr['boxes'])}\n")
    print("wrote", DATA / "data.yaml")


if __name__ == "__main__":
    main()
