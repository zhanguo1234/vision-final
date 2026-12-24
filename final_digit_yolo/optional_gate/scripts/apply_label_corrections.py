from pathlib import Path
import json
import shutil

P = Path(__file__).resolve().parents[1]
src, dst = P / "dataset_neg", P / "dataset_v4"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
labels_by_name = json.loads((P / "reports" / "labels_v4_by_name.json").read_text(encoding="utf-8"))
written = 0
for split in ("train", "val", "test"):
    for lbl in sorted((dst / "labels" / split).glob("*.txt")):
        rec = labels_by_name.get(lbl.stem)
        if rec is None:
            continue
        lines = ["0 " + " ".join(f"{v:.6f}" for v in l["yolo"]) for l in rec]
        lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1
(dst / "data.yaml").write_text(
    "path: C:/Users/fgz/Desktop/rbwokd/final_digit_yolo/optional_gate/dataset_v4\n"
    "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: gate\n", encoding="utf-8")
stats = {s: {"images": len(list((dst / "images" / s).glob("*"))), "labels": len(list((dst / "labels" / s).glob("*.txt"))),
             "boxes": sum(len(x.read_text(encoding="utf-8").splitlines()) for x in (dst / "labels" / s).glob("*.txt"))} for s in ("train", "val", "test")}
print("rewritten labels", written, stats)
