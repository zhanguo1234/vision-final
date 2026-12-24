"""把背景负样本并入训练集，验证/测试保持 v2 不变。"""
import json
import shutil
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "dataset"
DST = PROJ / "dataset_neg"
NEG = PROJ / "negative_data"


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    meta = json.loads((NEG / "negative_meta.json").read_text(encoding="utf-8"))
    names = [m["name"] for m in meta["images"]]
    for n in names:
        shutil.copy2(NEG / "images" / (n + ".jpg"), DST / "images" / "train" / (n + ".jpg"))
        shutil.copy2(NEG / "labels" / (n + ".txt"), DST / "labels" / "train" / (n + ".txt"))
    for split in ("val", "test"):
        assert sorted(p.name for p in (DST / "images" / split).glob("*.jpg")) == sorted(p.name for p in (SRC / "images" / split).glob("*.jpg"))
    train_imgs = sorted(p.name for p in (DST / "images" / "train").glob("*.jpg"))
    (DST / "splits").mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        names_s = [p.name for p in sorted((DST / "images" / split).glob("*.jpg"))]
        (DST / "splits" / f"{split}.txt").write_text(
            "".join(f"images/{split}/{n}\n" for n in names_s), encoding="utf-8")
    stats = {
        "note": "dataset_neg = v2 train + 72 background-only images; val/test untouched",
        "negatives": {"count": len(names), "by_water": {w: sum(1 for m in meta["images"] if m["water"] == w) for w in ("clear", "training", "overcast")},
                      "by_kind": {k: sum(1 for m in meta["images"] if m["kind"] == k) for k in ("ball", "wall")},
                      "max_gate_visible_px": max(max(m["gate_visible_px"]) for m in meta["images"]),
                      "names": names},
        "train_images": len(train_imgs),
        "val_images": len(list((DST / "images" / "val").glob("*.jpg"))),
        "test_images": len(list((DST / "images" / "test").glob("*.jpg"))),
        "train_labels": len(list((DST / "labels" / "train").glob("*.txt"))),
        "note_empty_train_labels": sum(1 for p in (DST / "labels" / "train").glob("*.txt") if not p.read_text().strip()),
    }
    (PROJ / "reports" / "dataset_neg_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    (DST / "data.yaml").write_text(
        f"path: {DST.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: gate\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "negatives"}, ensure_ascii=False))
    print(stats["negatives"]["by_water"], stats["negatives"]["by_kind"], stats["negatives"]["max_gate_visible_px"])


if __name__ == "__main__":
    main()
