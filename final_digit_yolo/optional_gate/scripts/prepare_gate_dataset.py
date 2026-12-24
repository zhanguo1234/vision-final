"""按采集清单和近重复排除表生成最终门框数据集、清单和统计。"""
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

PROJ = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GATE_DATA", PROJ / "data_v2"))
OUT = Path(os.environ.get("GATE_OUT", PROJ / "dataset"))
REPORTS = PROJ / "reports"
SPLITS = PROJ / "splits"
W, H = 1280, 720
SPLIT_NAMES = ["train", "val", "test"]


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SPLITS / "exclusions.json").read_text(encoding="utf-8"))
    excluded = {e["name"]: e for e in audit["excluded"]}
    records = []
    sessions = []
    for p in sorted((DATA / "captures").glob("*.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        sessions.append({k: meta[k] for k in ["session", "split", "seed", "requested", "accepted", "attempts", "rejected"]})
        records.extend(meta["records"])

    problems = []
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in SPLIT_NAMES:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    owner = {}
    for s in sessions:
        if s["session"] in owner:
            problems.append(f"duplicate session {s['session']}")
        owner[s["session"]] = s["split"]
    kept = []
    for r in records:
        if owner.get(r["session"]) != r["split"]:
            problems.append(f"session leak {r['name']} {r['session']} -> {r['split']}")
        if r["name"] in excluded:
            continue
        kept.append(r)
        img = DATA / "images" / r["split"] / (r["name"] + ".jpg")
        lbl = DATA / "labels" / r["split"] / (r["name"] + ".txt")
        if not img.is_file() or not lbl.is_file():
            problems.append(f"missing image/label for {r['name']}")
            continue
        im = cv2.imread(str(img))
        if im is None or im.shape[:2] != (H, W):
            problems.append(f"bad image {img.name}: {None if im is None else im.shape}")
        lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != len(r["labels"]):
            problems.append(f"label line mismatch {lbl.name}: {len(lines)} vs {len(r['labels'])}")
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5 or parts[0] != "0":
                problems.append(f"bad label line {lbl.name}: {ln}")
                continue
            vals = [float(x) for x in parts[1:]]
            if not all(0 <= v <= 1 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                problems.append(f"bad normalized box {lbl.name}: {ln}")
        shutil.copy2(img, OUT / "images" / r["split"] / img.name)
        shutil.copy2(lbl, OUT / "labels" / r["split"] / lbl.name)

    by_split = defaultdict(list)
    for r in kept:
        by_split[r["split"]].append(r)
    stats = {
        "width": W, "height": H, "source": str(DATA), "output": str(OUT),
        "excluded": len(excluded), "sessions": sessions, "splits": {}, "problems": problems,
    }
    for split in SPLIT_NAMES:
        rs = by_split[split]
        boxes = sum(len(r["labels"]) for r in rs)
        waters = Counter(r["pose"]["water"] for r in rs)
        targets = Counter(r["pose"]["target"] for r in rs)
        branches = Counter(r["branch"] for r in rs)
        multi = sum(1 for r in rs if len(r["labels"]) > 1)
        clipped_images = sum(1 for r in rs if any(l.get("clipped") for l in r["labels"]))
        size_bins = Counter()
        depth_bins = Counter()
        vis_bins = Counter()
        for r in rs:
            for l in r["labels"]:
                w = (l["bbox_xyxy"][2] - l["bbox_xyxy"][0]) / W
                h = (l["bbox_xyxy"][3] - l["bbox_xyxy"][1]) / H
                area = w * h
                size_bins["<0.05%" if area < 0.0005 else "0.05-0.2%" if area < 0.002 else "0.2-0.8%" if area < 0.008 else "0.8-3%" if area < 0.03 else ">=3%"] += 1
                d = l["gt"]["depth"]
                depth_bins["<3m" if d < 3 else "3-4.5m" if d < 4.5 else "4.5-6m" if d < 6 else "6-8m" if d < 8 else ">=8m"] += 1
                v = l["vis_ratio"]
                vis_bins["0.50-0.70" if v < 0.7 else "0.70-0.85" if v < 0.85 else "0.85-1.00"] += 1
        stats["splits"][split] = {
            "images": len(rs), "boxes": boxes, "boxes_per_image": round(boxes / max(1, len(rs)), 3),
            "multi_gate_images": multi, "images_with_clipped_box": clipped_images,
            "by_water": dict(waters), "by_target": dict(targets), "by_branch": dict(branches),
            "box_area_ratio_bins": dict(size_bins), "gt_depth_bins": dict(depth_bins), "vis_ratio_bins": dict(vis_bins),
        }
        lines = [f"images/{split}/{r['name']}.jpg" for r in sorted(rs, key=lambda x: x["name"])]
        (SPLITS / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["splits"][split]["name_list"] = f"splits/{split}.txt"

    yaml = (
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: gate\n"
    )
    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    stats["data_yaml"] = yaml
    stats["ok"] = not problems
    (REPORTS / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: stats["splits"][k] for k in SPLIT_NAMES}, ensure_ascii=False, indent=1))
    print("sessions:", [(s["session"], s["split"], s["accepted"], s["attempts"]) for s in sessions])
    print("problems:", len(problems))
    if problems:
        for p in problems[:20]:
            print(" -", p)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
