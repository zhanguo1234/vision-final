"""把最终门框数据集的 YOLO 标注画回原图，输出人工复核拼图（只读数据）。"""
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[3]
PROJ = Path(__file__).resolve().parents[1]
DATA = PROJ / "dataset_v4"
OUT = PROJ / "reports" / "annotation_review"
COLORS = [(80, 220, 255), (80, 255, 120), (255, 170, 70), (255, 120, 255)]


def load_meta():
    meta = {}
    for p in sorted((PROJ / "data_v2" / "captures").glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        for r in m["records"]:
            meta[r["name"]] = r
    return meta


def draw(im, labels):
    im = im.copy()
    for i, l in enumerate(labels):
        x, y, w, h = l
        b = [int(round((x - w / 2) * 1280)), int(round((y - h / 2) * 720)), int(round((x + w / 2) * 1280)), int(round((y + h / 2) * 720))]
        c = COLORS[i % len(COLORS)]
        cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), c, 2)
        tag = f"gate {i + 1}  {w * 1280:.0f}x{h * 720:.0f}px"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = b[1] - 5 if b[1] - th - 8 > 0 else b[1] + th + 6
        cv2.rectangle(im, (b[0], ty - th - 4), (b[0] + tw + 6, ty + 4), (20, 20, 20), -1)
        cv2.putText(im, tag, (b[0] + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    stats = {"sheets": {}, "picked": {}}
    for split in ["train", "val", "test"]:
        names = sorted(p.stem for p in (DATA / "images" / split).glob("*.jpg"))
        recs = []
        for name in names:
            lines = [ln.split() for ln in (DATA / "labels" / split / (name + ".txt")).read_text(encoding="utf-8").splitlines() if ln.strip()]
            labels = [[float(v) for v in ln[1:5]] for ln in lines]
            r = dict(meta.get(name, {"name": name, "pose": {"water": "negative"}, "branch": "negatives", "labels": []}))
            r["ylabels"] = labels
            recs.append(r)
        picks = []

        def take(pred, tag):
            for r in recs:
                if r["name"] not in [x["name"] for x in picks] and pred(r):
                    picks.append(r)
                    stats["picked"].setdefault(split, []).append({"name": r["name"], "reason": tag, "labels": len(r["labels"]), "water": r["pose"]["water"]})
                    return
        take(lambda r: len(r["labels"]) == 3 and r["pose"]["water"] == "clear", "3 gates / clear")
        take(lambda r: len(r["labels"]) == 3 and r["pose"]["water"] == "training", "3 gates / training")
        take(lambda r: len(r["labels"]) == 3 and r["pose"]["water"] == "overcast", "3 gates / overcast")
        take(lambda r: len(r["labels"]) == 2 and r["pose"]["water"] == "clear", "2 gates / clear")
        take(lambda r: len(r["labels"]) == 2 and any(l.get("clipped") for l in r["labels"]), "2 gates / clipped")
        take(lambda r: len(r["labels"]) == 1 and any(l.get("clipped") for l in r["labels"]), "1 gate / clipped")
        take(lambda r: len(r["labels"]) == 1 and min(l["gt"]["depth"] for l in r["labels"]) < 3.2, "1 gate / near")
        take(lambda r: len(r["labels"]) == 1 and 3.8 <= min(l["gt"]["depth"] for l in r["labels"]) < 5.2, "1 gate / mid")
        take(lambda r: len(r["labels"]) == 1 and min(l["gt"]["depth"] for l in r["labels"]) >= 5.0, "1 gate / far")
        for r in recs:
            if len(picks) >= 9:
                break
            if r["name"] not in [x["name"] for x in picks]:
                picks.append(r)
        picks = picks[:9]
        tiles = []
        for r in picks:
            im = cv2.imread(str(DATA / "images" / split / (r["name"] + ".jpg")))
            ov = draw(im, r["ylabels"])
            ov = cv2.resize(ov, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(ov, (0, 326), (640, 360), (0, 0, 0), -1)
            cv2.putText(ov, f"{r['name']} | {r['pose']['water']} | {r['branch']} | {len(r['labels'])} gate(s)", (8, 349), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
            tiles.append(ov)
        while len(tiles) < 9:
            tiles.append(255 * __import__("numpy").ones((360, 640, 3), dtype="uint8"))
        rows = [cv2.hconcat(tiles[i * 3:(i + 1) * 3]) for i in range(3)]
        sheet = cv2.vconcat(rows)
        cv2.imwrite(str(OUT / f"{split}_sheet.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        wide = next((r for r in picks if len(r["labels"]) == 3 and any(l.get("clipped") for l in r["labels"])), next((r for r in picks if len(r["labels"]) == 3), picks[0]))
        im = cv2.imread(str(DATA / "images" / split / (wide["name"] + ".jpg")))
        cv2.imwrite(str(OUT / f"{split}_fullres.jpg"), draw(im, wide["ylabels"]), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        stats["sheets"][split] = {"sheet": f"{split}_sheet.jpg", "fullres": f"{split}_fullres.jpg", "fullres_name": wide["name"], "picked": [r["name"] for r in picks]}
    (PROJ / "reports" / "annotation_review.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats["sheets"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
