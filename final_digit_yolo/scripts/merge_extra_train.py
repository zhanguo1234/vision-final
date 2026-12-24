"""合并第二轮补充的绿色/阴天训练帧，并在合并前按同一判据排除与 val/test 近重复的帧。"""
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
DATA = PROJ / "data" / "final_digit"
REPORTS = PROJ / "reports"
EXTRA_FILE = sys.argv[1] if len(sys.argv) > 1 else "caption_manifest_extra.json"
TAG = Path(EXTRA_FILE).stem.replace("caption_manifest_", "")
WORK = ROOT / "_work" / ("near_duplicate_excluded_" + TAG)
RULE = {"pose_xyz_m_lt": 0.25, "pose_ang_rad_lt": 0.13, "gray_mae_0_255_lt": 12.0, "same_water": True}


def small(path):
    im = cv2.imread(str(path))
    if im is None:
        raise SystemExit(f"读图失败: {path}")
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    main_manifest = json.loads((DATA / "caption_manifest.json").read_text(encoding="utf-8"))
    extra = json.loads((DATA / EXTRA_FILE).read_text(encoding="utf-8"))
    extra_sessions = {s["id"] for s in extra["sessions"]}
    if any(f["session"] in extra_sessions or f["id"] in {e["id"] for e in extra["frames"]} for f in main_manifest["frames"]):
        raise SystemExit("main manifest 已包含补充帧，拒绝重复合并")
    if any(f["split"] != "train" for f in extra["frames"]):
        raise SystemExit("补充帧必须全部是 train")
    by_id = {f["id"]: f for f in main_manifest["frames"]}
    by_id_extra = {f["id"]: f for f in extra["frames"]}
    ev = [f for f in main_manifest["frames"] if f["split"] in ("val", "test")]
    ev_small = {f["id"]: small(DATA / "images" / f["split"] / (f["id"] + ".jpg")) for f in ev}
    WORK.mkdir(parents=True, exist_ok=True)
    kept, dropped, near = [], [], []
    for f in extra["frames"]:
        if f["id"] in by_id:
            raise SystemExit(f"id 冲突: {f['id']}")
        img = DATA / "images" / "train" / (f["id"] + ".jpg")
        lbl = DATA / "labels" / "train" / (f["id"] + ".txt")
        moved_already = (not img.exists()) and (WORK / img.name).exists() and (WORK / lbl.name).exists()
        if not moved_already and (not img.exists() or not lbl.exists()):
            raise SystemExit(f"缺少图片或标签: {f['id']}")
        lbl_path = lbl if lbl.exists() else WORK / lbl.name
        if len(lbl_path.read_text(encoding="utf-8").strip().splitlines()) != len(f["boxes"]):
            raise SystemExit(f"标签数与 manifest 不一致: {f['id']}")
        a = small(img if img.exists() else WORK / img.name)
        matches = []
        for b in ev:
            if f["water"] != b["water"]:
                continue
            dp = math.dist([f["pose"][k] for k in "xyz"], [b["pose"][k] for k in "xyz"])
            da = math.hypot(f["pose"]["heading"] - b["pose"]["heading"], f["pose"]["pitch"] - b["pose"]["pitch"])
            if dp < RULE["pose_xyz_m_lt"] and da < RULE["pose_ang_rad_lt"]:
                mae = float(np.abs(a - ev_small[b["id"]]).mean())
                if mae < RULE["gray_mae_0_255_lt"]:
                    matches.append({"eval": b["id"], "split": b["split"], "pose_xyz_m": round(dp, 4), "pose_ang_rad": round(da, 4), "gray_mae": round(mae, 3)})
        if matches or not img.exists():
            if not matches:
                raise SystemExit(f"图片缺失但不在近重复候选内: {f['id']}")
            matches.sort(key=lambda m: m["gray_mae"])
            if img.exists():
                shutil.move(str(img), str(WORK / img.name))
                shutil.move(str(lbl), str(WORK / lbl.name))
            dropped.append({"id": f["id"], "nearest": matches[0], "matches": [m["eval"] for m in matches]})
            continue
        kept.append(f)

    main_manifest["frames"].extend(kept)
    main_manifest["sessions"].extend(extra["sessions"])
    ex = main_manifest["excluded"]
    ex["frames"].extend({"id": d["id"], "session": by_id_extra[d["id"]]["session"], "water": by_id_extra[d["id"]]["water"],
                         "shot": by_id_extra[d["id"]]["shot"], "nearest_eval": d["nearest"]["eval"], "eval_split": d["nearest"]["split"],
                         "gray_mae_0_255": d["nearest"]["gray_mae"], "pose_xyz_m": d["nearest"]["pose_xyz_m"],
                         "pose_ang_rad": d["nearest"]["pose_ang_rad"], "eval_matches": d["matches"]} for d in dropped)
    ex["count"] = len(ex["frames"])
    main_manifest["extraAddedAt"] = extra.get("finishedAt")
    (DATA / "caption_manifest.json").write_text(json.dumps(main_manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    sess = Counter(f["session"] for f in kept)
    summary = {"extra_frames": len(extra["frames"]), "kept": len(kept), "dropped": len(dropped), "per_session": dict(sess),
               "kept_per_class": {str(c): sum(1 for f in kept for b in f["boxes"] if b["cls"] == c) for c in range(10)},
               "dropped_detail": dropped, "rule": RULE}
    (REPORTS / (TAG + "_merge.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
