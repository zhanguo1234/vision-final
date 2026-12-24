"""Build dataset_v5 = dataset_v4 + the three train-only v5 capture sessions."""
import shutil
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "dataset_v4"
RAW = PROJ / "data_v5_raw"
OUT = PROJ / "dataset_v5"


def main():
    if OUT.exists():
        print(f"{OUT} already exists; remove it first if you really want to rebuild.")
        return 1
    shutil.copytree(SRC, OUT)
    for kind in ("images", "labels"):
        for src in sorted((RAW / kind / "train").iterdir()):
            if src.is_file():
                shutil.copy2(src, OUT / kind / "train" / src.name)
    yaml = "\n".join([
        f"path: {OUT.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: gate",
        "",
    ])
    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    counts = {k: len(list((OUT / "images" / k).glob("*.jpg"))) for k in ("train", "val", "test")}
    print("built", OUT, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
