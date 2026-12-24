"""合并第三轮难例并检查标签与跨集合近重复，生成 final_digit_v3。"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
BASE = PROJ / "data" / "final_digit"
HARD = PROJ / "data" / "hard_round3"
OUT = PROJ / "data" / "final_digit_v3"
WORK = ROOT / "_work" / "improve"
REPORTS = PROJ / "reports" / "round3"


def copy_split(split, src_images, src_labels):
    dst_i, dst_l = OUT / "images" / split, OUT / "labels" / split
    dst_i.mkdir(parents=True, exist_ok=True)
    dst_l.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_images.glob("*.jpg")):
        if (dst_i / p.name).exists():
            raise SystemExit(f"重名: {split}/{p.name}")
        shutil.copy2(p, dst_i / p.name)
        shutil.copy2(src_labels / (p.stem + ".txt"), dst_l / p.name.replace(".jpg", ".txt"))


def load_yolo(path):
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if not p:
            continue
        if len(p) != 5:
            raise SystemExit(f"标签格式错误: {path}: {ln}")
        rows.append((int(p[0]), *map(float, p[1:])))
    return rows


def dhash(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} 已存在，先确认并移走旧目录")
    REPORTS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    copy_split("train", BASE / "images" / "train", BASE / "labels" / "train")
    copy_split("val", BASE / "images" / "val", BASE / "labels" / "val")
    copy_split("test", BASE / "images" / "test", BASE / "labels" / "test")
    hard_train_before = len(list((OUT / "images" / "train").glob("*.jpg")))
    copy_split("train", HARD / "images" / "train", HARD / "labels" / "train")
    copy_split("heldout", HARD / "images" / "heldout", HARD / "labels" / "heldout")

    # 沿用原划分的泄漏规则：同水面、相机位置差 <0.25 m、姿态差 <0.13 rad 且 64x36 灰度 MAE <12。
    # 新难例与旧 val/test、新留出与所有训练/验证/测试帧逐对检查，命中的帧移出 v3。
    meta0 = {}
    old0 = json.loads((BASE / "caption_manifest.json").read_text(encoding="utf-8"))
    for f in old0["frames"]:
        meta0[f["id"]] = {"split": f["split"], "water": f["water"], "pose": f["pose"]}
    for tag, split in (("train", "train"), ("heldout", "heldout")):
        d = json.loads((WORK / f"hard_round3_{tag}.json").read_text(encoding="utf-8"))
        for f in d["frames"]:
            meta0[f["id"]] = {"split": split, "water": f["water"], "pose": f["pose"]}
    sm_cache = {}

    def sm0(fid):
        if fid not in sm_cache:
            im = cv2.imread(str(OUT / "images" / meta0[fid]["split"] / (fid + ".jpg")))
            sm_cache[fid] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        return sm_cache[fid]

    def rule_match(a, b):
        ma, mb = meta0[a], meta0[b]
        if ma["water"] != mb["water"]:
            return None
        pa, pb = ma["pose"], mb["pose"]
        dp = float(np.sqrt(sum((pa[k] - pb[k]) ** 2 for k in "xyz")))
        da = float(np.hypot(pa["heading"] - pb["heading"], pa["pitch"] - pb["pitch"]))
        if dp >= 0.25 or da >= 0.13:
            return None
        mae = float(np.abs(sm0(a) - sm0(b)).mean())
        if mae >= 12.0:
            return None
        return {"pose_xyz_m": round(dp, 4), "pose_ang_rad": round(da, 4), "gray_mae": round(mae, 3)}

    ev = [i for i, m in meta0.items() if m["split"] in ("val", "test")]
    oldtr = [i for i, m in meta0.items() if m["split"] == "train" and not i.startswith("htr_")]
    htr = [i for i in meta0 if i.startswith("htr_")]
    hld = [i for i in meta0 if i.startswith("hld_")]
    drop_train = {}
    for a in htr:
        for b in ev:
            r = rule_match(a, b)
            if r:
                drop_train.setdefault(a, []).append({"match": b, **r})
    kept_htr = [a for a in htr if a not in drop_train]
    drop_held = {}
    for a in hld:
        for b in oldtr + kept_htr + ev:
            r = rule_match(a, b)
            if r:
                drop_held.setdefault(a, []).append({"match": b, **r})
    excluded = {"rule": {"same_water": True, "pose_xyz_m_lt": 0.25, "pose_ang_rad_lt": 0.13, "gray_mae_0_255_lt": 12.0},
                "hard_train": drop_train, "heldout": drop_held, "hard_train_count": len(drop_train), "heldout_count": len(drop_held)}
    for fid in list(drop_train) + list(drop_held):
        sp = "train" if fid in drop_train else "heldout"
        (OUT / "images" / sp / (fid + ".jpg")).unlink()
        (OUT / "labels" / sp / (fid + ".txt")).unlink()
    (REPORTS / "round3_excluded_frames.json").write_text(json.dumps(excluded, ensure_ascii=False, indent=1), encoding="utf-8")
    print("screen excluded: hard_train", len(drop_train), "heldout", len(drop_held))

    stats = {"splits": {}, "labels": {}, "frame_sizes": {}}
    all_meta = {}
    for split in ("train", "val", "test", "heldout"):
        imgs = sorted((OUT / "images" / split).glob("*.jpg"))
        labels = sorted((OUT / "labels" / split).glob("*.txt"))
        assert {p.stem for p in imgs} == {p.stem for p in labels}, f"{split}: 图片/标签不一一对应"
        cnt = Counter()
        boxes = 0
        per_class_images = Counter()
        bad = []
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                raise SystemExit(f"读图失败 {p}")
            hpx, wpx = im.shape[:2]
            rows = load_yolo(OUT / "labels" / split / (p.stem + ".txt"))
            if not rows:
                bad.append({"id": p.stem, "reason": "empty_label"})
            for cls, cx, cy, w, h in rows:
                boxes += 1
                cnt[cls] += 1
                if not (0 <= cls <= 9 and 0 < w <= 1 and 0 < h <= 1 and 0 <= cx - w / 2 and cx + w / 2 <= 1 and 0 <= cy - h / 2 and cy + h / 2 <= 1):
                    bad.append({"id": p.stem, "label": [cls, cx, cy, w, h]})
            for c in {r[0] for r in rows}:
                per_class_images[c] += 1
        stats["splits"][split] = {"images": len(imgs), "boxes": boxes, "empty": sum(1 for p in imgs if not load_yolo(OUT / "labels" / split / (p.stem + ".txt"))), "bad": bad}
        stats["labels"][split] = {str(c): cnt[c] for c in range(10)}
        stats["frame_sizes"][split] = {}
        print(split, stats["splits"][split], stats["labels"][split])

    yaml = f"""path: {OUT.as_posix()}
train: images/train
val: images/val
test: images/test
nc: 10
names:
""" + "".join(f"  - '{i}'\n" for i in range(10))
    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    held_yaml = yaml.replace("test: images/test", "test: images/heldout")
    (OUT / "data_heldout.yaml").write_text(held_yaml, encoding="utf-8")

    # 近重复审计：dHash 候选再用低分辨率灰度 MAE 复核，并参考采集时的相机位姿。
    meta = {}
    old = json.loads((BASE / "caption_manifest.json").read_text(encoding="utf-8"))
    for f in old["frames"]:
        meta[f["id"]] = {"split": f["split"], "water": f["water"], "pose": f["pose"], "order": f.get("order") or f.get("digits")}
    for tag, split in (("train", "train"), ("heldout", "heldout")):
        d = json.loads((WORK / f"hard_round3_{tag}.json").read_text(encoding="utf-8"))
        for f in d["frames"]:
            meta[f["id"]] = {"split": split, "water": f["water"], "pose": f["pose"], "order": None}
    ids, split_of, bits, small, missing = [], [], [], [], []
    for split in ("train", "val", "test", "heldout"):
        for p in sorted((OUT / "images" / split).glob("*.jpg")):
            im = cv2.imread(str(p))
            if p.stem not in meta:
                missing.append(p.stem)
                continue
            ids.append(p.stem); split_of.append(split); bits.append(dhash(im))
            small.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32))
    bits = np.array(bits); small = np.array(small); split_of = np.array(split_of)
    print("meta missing", len(missing), missing[:10])
    pairs = []
    n = len(ids)
    for i in range(n):
        if i % 100 == 0:
            print("dhash", i, "/", n)
        j = np.arange(i + 1, n)
        cross = split_of[j] != split_of[i]
        ham = np.bitwise_xor(bits[i], bits[j]).sum(axis=1)
        sel = j[cross & (ham <= 10)]
        for k in sel:
            k = int(k)
            mae = float(np.abs(small[i] - small[k]).mean())
            pairs.append((int(np.bitwise_xor(bits[i], bits[k]).sum()), round(mae, 2), ids[i], ids[k]))
    pairs.sort(key=lambda x: (x[0], x[1]))
    rows = []
    for ham, mae, a, b in pairs[:80]:
        ma, mb = meta[a], meta[b]
        pa, pb = ma["pose"], mb["pose"]
        dp = float(np.sqrt(sum((pa[k] - pb[k]) ** 2 for k in "xyz")))
        da = float(np.sqrt((pa["heading"] - pb["heading"]) ** 2 + (pa["pitch"] - pb["pitch"]) ** 2))
        rows.append({"a": a, "b": b, "dhash_hamming": ham, "gray_mae": mae, "same_water": ma["water"] == mb["water"], "pose_xyz_m": round(dp, 3), "pose_ang_rad": round(da, 3), "a_split": split_of[ids.index(a)], "b_split": split_of[ids.index(b)]})
    dhash_low = [r for r in rows if r["dhash_hamming"] <= 6 and r["gray_mae"] < 12.0]
    suspicious = [r for r in dhash_low if r["same_water"] and r["pose_xyz_m"] < 0.25 and r["pose_ang_rad"] < 0.13]
    audit = {"pairs_checked": n * (n - 1) // 2, "candidates_dhash_le10": len(pairs), "top80": rows,
             "screening_rule": excluded["rule"], "screened_out": {"hard_train": len(drop_train), "heldout": len(drop_held)},
             "suspicious_rule": "dHash<=6 & MAE<12 & same water & pose<0.25m/0.13rad",
             "suspicious": suspicious, "dhash_low_mae_candidates": dhash_low,
             "note": "先用原 pose+MAE 规则删掉硬负样本和高相似留出帧，再对剩余全部跨集合对做 dHash 初筛。低 dHash 但位姿/水面不同的对，是不同机位/不同数字排列的墙面远景，不构成同一画面泄漏。"}
    (REPORTS / "round3_similarity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print("cross candidates<=10:", len(pairs), "suspicious:", len(suspicious))
    for r in rows[:10]:
        print(r)
    stats["hard_train_added"] = stats["splits"]["train"]["images"] - hard_train_before
    stats["excluded"] = {"hard_train": len(drop_train), "heldout": len(drop_held), "rule": excluded["rule"]}
    stats["similarity"] = {"cross_candidates_dhash_le10": len(pairs), "pose_rule_suspicious": suspicious, "dhash_low_mae_candidates": len(dhash_low), "top10": rows[:10]}
    (WORK / "round3_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
