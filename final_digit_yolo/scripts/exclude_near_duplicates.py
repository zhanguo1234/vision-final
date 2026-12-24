"""按 位姿接近 + 像素接近 判据，把与 val/test 近重复的训练帧移出训练集。"""
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
DATA = PROJ / "data" / "final_digit"
REPORTS = PROJ / "reports"
WORK = ROOT / "_work" / "near_duplicate_excluded"
RULE = {"pose_xyz_m_lt": 0.25, "pose_ang_rad_lt": 0.13, "gray_mae_0_255_lt": 12.0, "same_water": True}
# 同一 green/triple_center 视角仅横移 0.85 m，仍与 val_b_0084 高度相似（灰度 MAE 6.08），一并剔除
EXTRA = {"tr_c_0087": {"nearest_eval": "val_b_0084", "eval_split": "val", "gray_mae_0_255": 6.08,
                       "pose_xyz_m": 0.85, "pose_ang_rad": 0.027, "eval_matches": ["val_b_0083", "val_b_0084", "val_b_0087"]}}


def main():
    full = json.loads((DATA / "caption_manifest.json").read_text(encoding="utf-8"))
    if "excluded" in full:
        raise SystemExit("manifest 已处理过，原清单在 reports/caption_manifest_full.json")
    frames = full["frames"]
    (REPORTS / "caption_manifest_full.json").write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")
    by_id = {f["id"]: f for f in frames}
    train = [f for f in frames if f["split"] == "train"]
    ev = [f for f in frames if f["split"] in ("val", "test")]
    cache = {}

    def small(f):
        if f["id"] not in cache:
            im = cv2.imread(str(DATA / "images" / f["split"] / (f["id"] + ".jpg")))
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            cache[f["id"]] = cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        return cache[f["id"]]

    pairs = []
    for a in train:
        for b in ev:
            if a["water"] != b["water"]:
                continue
            dp = math.dist([a["pose"][k] for k in "xyz"], [b["pose"][k] for k in "xyz"])
            da = math.hypot(a["pose"]["heading"] - b["pose"]["heading"], a["pose"]["pitch"] - b["pose"]["pitch"])
            if dp < RULE["pose_xyz_m_lt"] and da < RULE["pose_ang_rad_lt"]:
                mae = float(np.abs(small(a) - small(b)).mean())
                if mae < RULE["gray_mae_0_255_lt"]:
                    pairs.append({"train": a["id"], "eval": b["id"], "eval_split": b["split"], "water": a["water"],
                                  "pose_xyz_m": round(dp, 4), "pose_ang_rad": round(da, 4), "gray_mae_0_255": round(mae, 3)})
    pairs.sort(key=lambda r: r["gray_mae_0_255"])
    drop = sorted({p["train"] for p in pairs} | set(EXTRA))
    per = {i: [p for p in pairs if p["train"] == i] for i in drop}
    for d in drop:
        if per[d]:
            p = per[d][0]
            ev_ids = sorted({x["eval"] for x in per[d]})
            print(f"drop {d}: nearest {p['eval']} ({p['eval_split']}) mae={p['gray_mae_0_255']} pose={p['pose_xyz_m']}m/{p['pose_ang_rad']}rad  eval_matches={ev_ids}")
        else:
            print(f"drop {d}: extra borderline near-duplicate {EXTRA[d]['nearest_eval']} mae={EXTRA[d]['gray_mae_0_255']}")
    (WORK / "images").mkdir(parents=True, exist_ok=True)
    (WORK / "labels").mkdir(parents=True, exist_ok=True)
    excluded = []
    for did in drop:
        src_i = DATA / "images" / "train" / (did + ".jpg")
        src_l = DATA / "labels" / "train" / (did + ".txt")
        shutil.move(str(src_i), str(WORK / "images" / (did + ".jpg")))
        shutil.move(str(src_l), str(WORK / "labels" / (did + ".txt")))
        f = by_id[did]
        excluded.append({"id": did, "session": f["session"], "water": f["water"], "shot": f["shot"],
                         "nearest_eval": EXTRA[did]["nearest_eval"] if not per[did] else per[did][0]["eval"],
                         "eval_split": EXTRA[did]["eval_split"] if not per[did] else per[did][0]["eval_split"],
                         "gray_mae_0_255": EXTRA[did]["gray_mae_0_255"] if not per[did] else per[did][0]["gray_mae_0_255"],
                         "pose_xyz_m": EXTRA[did]["pose_xyz_m"] if not per[did] else per[did][0]["pose_xyz_m"],
                         "pose_ang_rad": EXTRA[did]["pose_ang_rad"] if not per[did] else per[did][0]["pose_ang_rad"],
                         "eval_matches": EXTRA[did]["eval_matches"] if not per[did] else sorted({x["eval"] for x in per[did]})})
    out = dict(full)
    out["frames"] = [f for f in frames if f["id"] not in set(drop)]
    out["excluded"] = {"rule": RULE, "count": len(drop), "frames": excluded}
    (DATA / "caption_manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (REPORTS / "near_duplicate_exclusion.json").write_text(json.dumps({"rule": RULE, "count": len(drop), "frames": excluded, "pairs": pairs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("excluded", len(drop), "from train; remaining", Counter(f["split"] for f in out["frames"]))
    print("by session", Counter(by_id[d]["session"] for d in drop))


if __name__ == "__main__":
    main()
