"""统计 dataset_v4 各 split 之间的近邻图像对，结果写入 reports/split_similarity_audit.json。"""
import hashlib
import json

import cv2
import numpy as np
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
DATA = PROJ / "dataset_v4"
SPLITS = ["train", "val", "test"]


def load(split):
    names = sorted(p.stem for p in (DATA / "images" / split).glob("*.jpg"))
    bits = []
    hashes = []
    for name in names:
        p = DATA / "images" / split / (name + ".jpg")
        hashes.append(hashlib.md5(p.read_bytes()).hexdigest())
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits.append((small[:, 1:] > small[:, :-1]).reshape(-1))
    return names, np.array(bits), hashes


def mae(a_name, a_split, b_name, b_split):
    a = cv2.resize(cv2.imread(str(DATA / "images" / a_split / (a_name + ".jpg")), cv2.IMREAD_GRAYSCALE), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(cv2.imread(str(DATA / "images" / b_split / (b_name + ".jpg")), cv2.IMREAD_GRAYSCALE), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(a - b).mean())


meta = {s: load(s) for s in SPLITS}
img_hash = {}
for s in SPLITS:
    for name, h in zip(meta[s][0], meta[s][2]):
        img_hash.setdefault(h, []).append(f"{s}/{name}")
dup_groups = [v for v in img_hash.values() if len(v) > 1]
by_split = {}
rows = []
for ia, sa in enumerate(SPLITS):
    for sb in SPLITS[ia + 1:]:
        na, ba, _ = meta[sa]
        nb, bb, _ = meta[sb]
        for i, a in enumerate(na):
            ham = (bb != ba[i]).sum(axis=1)
            for j in np.flatnonzero(ham <= 10):
                rows.append((int(ham[j]), sa, a, sb, nb[j]))
        by_split[f"{sa}_vs_{sb}"] = {"pairs_total": len(na) * len(nb)}
rows.sort(key=lambda x: (x[0], x[1], x[2], x[4]))
for i, r in enumerate(rows):
    rows[i] = (r[0], r[1], r[2], r[3], r[4], mae(r[2], r[1], r[4], r[3]))
by_split["hamming_le"] = {}
for h in (3, 4, 6, 8, 10):
    sel = [r for r in rows if r[0] <= h]
    by_split["hamming_le"][str(h)] = {"pairs": len(sel), "with_gray_mae_le_6": sum(1 for r in sel if r[5] <= 6.0), "with_gray_mae_le_8": sum(1 for r in sel if r[5] <= 8.0)}
out = {
    "dataset": "dataset_v4",
    "images": {s: len(meta[s][0]) for s in SPLITS},
    "method": {
        "dhash": "cv2 gray -> resize(9,8,INTER_AREA) -> horizontal adjacent comparison (64 bits)",
        "gray_mae": "cv2 gray -> resize(160,90,INTER_AREA) -> mean absolute diff (0-255)",
        "scope": "all cross-split image pairs; exact md5 checked over all images",
    },
    "exact_md5_duplicates": {"groups": dup_groups, "count": len(dup_groups)},
    "cross_split": by_split,
    "closest_pairs": [
        {"hamming": r[0], "gray_mae": round(r[5], 2), "a": f"{r[1]}/{r[2]}", "b": f"{r[3]}/{r[4]}"}
        for r in rows[:8]
    ],
}
(PROJ / "reports" / "split_similarity_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "closest_pairs"}, ensure_ascii=False, indent=1))
print("closest:", *(f"{r[0]} {r[1]}/{r[2]} <-> {r[3]}/{r[4]} mae={r[5]:.2f}" for r in rows[:8]), sep="\n")
