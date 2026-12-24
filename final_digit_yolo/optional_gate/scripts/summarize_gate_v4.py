"""汇总最终门框数据集 dataset_v4 的图片、框、水况、门位和深度分布。"""
import json
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parents[1]
DATA = P / "dataset_v4"

meta = {}
for file in sorted((P / "data_v2" / "captures").glob("*.json")):
    for r in json.loads(file.read_text(encoding="utf-8"))["records"]:
        meta[r["name"]] = r
labels = json.loads((P / "reports" / "labels_v4_by_name.json").read_text(encoding="utf-8"))


def depth_bin(d):
    for lo, hi, name in [(0, 3, "<3m"), (3, 4.5, "3-4.5m"), (4.5, 6, "4.5-6m"), (6, 8, "6-8m")]:
        if lo <= d < hi:
            return name
    return ">=8m"


out = {"total": {}, "splits": {}}
tot = Counter()
splits_dir = P / "splits"
splits_dir.mkdir(exist_ok=True)
for split in ["train", "val", "test"]:
    imgs = sorted((DATA / "images" / split).glob("*.jpg"))
    (splits_dir / f"{split}.txt").write_text(
        "\n".join(f"images/{split}/{p.name}" for p in imgs) + "\n", encoding="utf-8")
    rows = []
    img_water, box_water, gate_names, depths, vis = Counter(), Counter(), Counter(), Counter(), Counter()
    for img in imgs:
        name = img.stem
        ls = labels.get(name, [])
        if name in meta:
            r = meta[name]
            water = r["pose"]["water"]
            branch = r["branch"]
            target = r["pose"].get("target", "")
        else:
            water = next((w for w in ("clear", "training", "overcast") if f"_{w}_" in name), "unknown")
            branch, target = "negative", "background"
        img_water[water] += 1
        for l in ls:
            gname = l["gate_name"]
            gate_names[gname] += 1
            box_water[water] += 1
            m = next(x for x in meta[name]["labels"] if x["gate_name"] == gname)
            depths[depth_bin(m["gt"]["depth"])] += 1
            v = m["vis_ratio"]
            vis["1.00" if v >= 0.999 else "0.95-0.99" if v >= 0.95 else "0.80-0.94" if v >= 0.80 else "<0.80"] += 1
        rows.append({"name": name, "water": water, "branch": branch, "target": target, "boxes": len(ls)})
    s = {
        "images": len(imgs), "labels": len(list((DATA / "labels" / split).glob("*.txt"))),
        "boxes": sum(r["boxes"] for r in rows), "empty_label_images": sum(r["boxes"] == 0 for r in rows),
        "multi_gate_images": sum(r["boxes"] >= 2 for r in rows), "three_gate_images": sum(r["boxes"] == 3 for r in rows),
        "images_by_water": dict(img_water), "boxes_by_water": dict(box_water), "boxes_by_gate": dict(gate_names),
        "boxes_by_depth": dict(depths), "boxes_by_vis": dict(vis),
        "images_by_branch": dict(Counter(r["branch"] for r in rows)),
        "clipped_boxes": sum(1 for img in imgs for l in labels.get(img.stem, []) if l.get("clipped")),
    }
    out["splits"][split] = s
    for k in ["images", "labels", "boxes", "empty_label_images", "multi_gate_images", "three_gate_images", "clipped_boxes"]:
        tot[k] += s[k]
out["total"] = dict(tot)
out["note"] = "dataset_v4 = v2 采集数据按可见掩膜修正 313 个框后，train 另加 72 张无门负样本；val/test 不加负样本。"
(P / "reports" / "dataset_v4_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
