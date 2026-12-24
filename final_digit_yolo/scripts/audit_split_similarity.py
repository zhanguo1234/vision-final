"""复核 dHash 候选近重复：逐对计算像素级差异与相机位姿差，导出最近对对照图。"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "final_digit_yolo"
DATA = PROJ / "data" / "final_digit"
REPORTS = PROJ / "reports"

manifest = json.loads((DATA / "caption_manifest.json").read_text(encoding="utf-8"))
frames = {f["id"]: f for f in manifest["frames"]}
pairs = json.loads((REPORTS / "dhash_near_pairs.json").read_text(encoding="utf-8"))
cache = {}


def small(fid):
    if fid not in cache:
        im = cv2.imread(str(DATA / "images" / frames[fid]["split"] / (fid + ".jpg")))
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        cache[fid] = (cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32),
                      cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32))
    return cache[fid]


def corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a.dot(b) / d) if d else 0.0


rows = []
for p in pairs:
    a, b = p["a"], p["b"]
    ga, ca = small(a[1]); gb, cb = small(b[1])
    fa, fb = frames[a[1]], frames[b[1]]
    pa, pb = fa["pose"], fb["pose"]
    dp = float(np.sqrt(sum((pa[k] - pb[k]) ** 2 for k in ("x", "y", "z"))))
    da = float(np.sqrt(sum((pa[k] - pb[k]) ** 2 for k in ("heading", "pitch"))))
    rows.append({"a": a[1], "b": b[1], "cross_split": a[0] != b[0], "hamming": p["hamming"],
                 "gray_mae": round(float(np.abs(ga - gb).mean()), 2), "gray_corr": round(corr(ga, gb), 4),
                 "color_mae": round(float(np.abs(ca - cb).mean()), 2), "same_water": fa["water"] == fb["water"],
                 "same_target": fa["target"] == fb["target"], "same_shot": fa["shot"] == fb["shot"],
                 "pose_xyz_m": round(dp, 3), "pose_ang_rad": round(da, 3), "a_water": fa["water"], "b_water": fb["water"]})
rows.sort(key=lambda r: r["gray_mae"])
(REPORTS / "similarity_audit.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
cross = [r for r in rows if r["cross_split"]]
print("pairs", len(rows), "cross", len(cross))
for key in ["gray_mae", "gray_corr", "color_mae", "pose_xyz_m", "pose_ang_rad"]:
    arr = np.array([r[key] for r in cross])
    if key == "gray_corr":
        print(key, "min/median/max", arr.min().round(3), np.median(arr).round(3), arr.max().round(3), "count>0.95:", int((arr > 0.95).sum()), ">0.98:", int((arr > 0.98).sum()))
    else:
        print(key, "min/median/max", arr.min().round(3), np.median(arr).round(3), arr.max().round(3), "count<3:", int((arr < 3).sum()), "count<1:", int((arr < 1).sum()))
print("same_water cross:", sum(r["same_water"] for r in cross), "same target:", sum(r["same_target"] for r in cross), "same shot:", sum(r["same_shot"] for r in cross))
print("top 12 closest cross-split:")
for r in [r for r in rows if r["cross_split"]][:12]:
    print(f"{r['a']} vs {r['b']} mae={r['gray_mae']} corr={r['gray_corr']} color_mae={r['color_mae']} pose={r['pose_xyz_m']}m/{r['pose_ang_rad']}rad water={r['a_water']}/{r['b_water']} shot={r['same_shot']} target={r['same_target']}")

# 对照图：最近 6 对跨集合 + 最近 2 对同集合
sel = [r for r in rows if r["cross_split"]][:6] + [r for r in rows if not r["cross_split"]][:2]
tw, th = 480, 292
sheet = np.full((len(sel) * th, tw * 2, 3), 30, np.uint8)
for i, r in enumerate(sel):
    for j, fid in enumerate((r["a"], r["b"])):
        im = cv2.imread(str(DATA / "images" / frames[fid]["split"] / (fid + ".jpg")))
        im = cv2.resize(im, (tw, th - 22), interpolation=cv2.INTER_AREA)
        sheet[i * th + 22:i * th + th, j * tw:(j + 1) * tw] = im
        cv2.putText(sheet, f"{fid} ({frames[fid]['water']})", (j * tw + 6, i * th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(sheet, f"mae={r['gray_mae']} corr={r['gray_corr']} dpose={r['pose_xyz_m']}m", (6, i * th + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(REPORTS / "closest_pair_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
