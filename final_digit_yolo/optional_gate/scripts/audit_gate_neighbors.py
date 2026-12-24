"""跨集合近重复审计：按同水况下的位姿距离、视角差和灰度 MAE 判定，并生成排除清单。"""
import json
import math
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GATE_DATA", ROOT / "data"))
REPORTS = ROOT / "reports"
SPLITS = ROOT / "splits"
FINAL = os.environ.get("GATE_AUDIT_FINAL") == "1"
RULES = {
    "same_water": True,
    "near_view": {"position_lt_m": 0.80, "view_angle_lt_rad": 0.30, "gray_mae_le": 6.0},
    "near_pose_cross_split": {"position_lt_m": 0.60, "view_angle_lt_rad": 0.25, "or_position_lt_m": 0.70, "or_view_angle_lt_rad": 0.15, "far_position_lt_m": 1.00, "far_view_angle_lt_rad": 0.06},
    "near_pose_intra_split": {"position_lt_m": 0.20, "view_angle_lt_rad": 0.06, "or_position_lt_m": 0.12, "or_view_angle_lt_rad": 0.12},
    "intra_split": {"position_lt_m": 0.25, "view_angle_lt_rad": 0.20, "gray_mae_le": 5.0},
    "keep_priority": ["test", "val", "train"],
    "gray_mae": "160x90, INTER_AREA, mean absolute difference",
}
PRIORITY = {"train": 0, "val": 1, "test": 2}


def load_records():
    records = []
    absent = 0
    for path in sorted((DATA / "captures").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        for r in meta["records"]:
            img = DATA / "images" / r["split"] / (r["name"] + ".jpg")
            if not img.is_file():
                absent += 1
                continue
            im = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
            r["thumb"] = cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            records.append(r)
    return records, absent


def pair_key(a, b):
    return "-".join(sorted((a, b)))


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    records, absent = load_records()
    pairs = []
    for i in range(len(records)):
        a = records[i]
        pa = a["pose"]
        for j in range(i + 1, len(records)):
            b = records[j]
            pb = b["pose"]
            if pa["water"] != pb["water"]:
                continue
            dist = math.dist((pa["x"], pa["y"], pa["z"]), (pb["x"], pb["y"], pb["z"]))
            ang = math.hypot(pa["h"] - pb["h"], pa["p"] - pb["p"])
            if dist >= 1.00 or ang >= 0.30:
                continue
            mae = float(np.abs(a["thumb"] - b["thumb"]).mean()) if dist < 0.80 else 999.0
            near_pose_strict = (dist < 0.60 and ang < 0.25) or (dist < 0.70 and ang < 0.15) or (dist < 1.00 and ang < 0.06)
            near_pose_local = (dist < 0.20 and ang < 0.06) or (dist < 0.12 and ang < 0.12)
            reasons = []
            same_split = a["split"] == b["split"]
            if same_split:
                if near_pose_local or (dist < 0.25 and ang < 0.20 and mae <= 5.0):
                    reasons.append("intra_duplicate")
            else:
                if dist < 0.80 and ang < 0.30 and mae <= 6.0:
                    reasons.append("near_view")
                if near_pose_strict:
                    reasons.append("near_pose")
            if not reasons:
                continue
            # 约定 a 在左；跨集合时把优先级低（train<val<test）的作为待删除方。
            if same_split:
                drop, keep = (a, b) if a["name"] > b["name"] else (b, a)
            else:
                drop, keep = (a, b) if PRIORITY[a["split"]] < PRIORITY[b["split"]] else (b, a)
            pairs.append({
                "a": a["name"], "b": b["name"], "a_split": a["split"], "b_split": b["split"],
                "session_a": a["session"], "session_b": b["session"], "water": pa["water"],
                "distance_m": round(dist, 4), "view_angle_rad": round(ang, 4), "gray_mae": round(mae, 3),
                "reasons": reasons, "drop": drop["name"], "keep": keep["name"],
            })

    pairs.sort(key=lambda p: (p["a_split"] == p["b_split"], -max(p["distance_m"] * 100, 0), p["gray_mae"]))
    dropped = {}
    for p in pairs:
        if p["drop"] in dropped or p["keep"] in dropped:
            continue
        dropped[p["drop"]] = p
    records_by_name = {r["name"]: r for r in records}
    excluded = []
    for name in sorted(dropped):
        r = records_by_name[name]
        matched = [p for p in pairs if name in (p["a"], p["b"])]
        excluded.append({
            "name": name, "split": r["split"], "session": r["session"],
            "reasons": sorted({x for p in matched for x in p["reasons"]}),
            "matched": [{
                "other": p["b"] if p["a"] == name else p["a"],
                "other_split": p["b_split"] if p["a"] == name else p["a_split"],
                "distance_m": p["distance_m"], "view_angle_rad": p["view_angle_rad"], "gray_mae": p["gray_mae"],
                "reasons": p["reasons"],
            } for p in matched[:8]],
        })
    kept = [r for r in records if r["name"] not in dropped]
    residual = [p for p in pairs if p["drop"] not in dropped and p["keep"] not in dropped]
    # 未触发排除规则但位姿相近的跨集合对，作为残余风险记录。
    close_kept = []
    for i in range(len(kept)):
        a = kept[i]; pa = a["pose"]
        for j in range(i + 1, len(kept)):
            b = kept[j]; pb = b["pose"]
            if a["split"] == b["split"] or pa["water"] != pb["water"]:
                continue
            dist = math.dist((pa["x"], pa["y"], pa["z"]), (pb["x"], pb["y"], pb["z"]))
            ang = math.hypot(pa["h"] - pb["h"], pa["p"] - pb["p"])
            if dist < 0.80 and ang < 0.25:
                mae = float(np.abs(a["thumb"] - b["thumb"]).mean())
                close_kept.append({"a": a["name"], "b": b["name"], "distance_m": round(dist, 3), "view_angle_rad": round(ang, 3), "gray_mae": round(mae, 2)})
    close_kept.sort(key=lambda x: x["distance_m"])
    before = Counter(r["split"] for r in records)
    after = Counter(r["split"] for r in kept)
    result = {
        "rules": RULES,
        "inputs": {"data_dir": str(DATA), "records_with_images": len(records), "absent_images": absent},
        "counts": {
            "candidate_pairs_before": len(pairs),
            "cross_split_pairs_before": sum(1 for p in pairs if p["a_split"] != p["b_split"]),
            "intra_split_pairs_before": sum(1 for p in pairs if p["a_split"] == p["b_split"]),
            "reasons_before": dict(Counter(x for p in pairs for x in p["reasons"])),
            "excluded_images": len(excluded),
            "excluded_by_split": dict(Counter(r["split"] for r in excluded)),
            "images_before": dict(before),
            "images_after": dict(after),
            "residual_pairs_after_exclusion": len(residual),
            "close_pairs_kept_below_rule": len(close_kept),
        },
        "excluded": excluded,
        "pairs": pairs,
        "close_pairs_kept": close_kept,
    }
    out_name = "neighbor_audit_after.json" if FINAL else "neighbor_audit.json"
    (REPORTS / out_name).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if not FINAL:
        (SPLITS / "exclusions.json").write_text(json.dumps({"rules": RULES, "excluded": excluded}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["counts"], ensure_ascii=False, indent=1))
    if excluded:
        print("excluded:", [(x["name"], x["reasons"]) for x in excluded[:12]])
    print("saved", REPORTS / out_name)
    if residual:
        print("WARNING residual candidates:", len(residual))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
