"""在验证集预测上扫描置信度阈值，输出逐阈值 TP/FP/FN 与 F1；不读取测试集。"""
import argparse
import csv
from pathlib import Path

from analyze_predictions import iou_xyxy, load_labels


def match(data, labels_dir, conf, iou_thr):
    per = {str(c): {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0, "misclassified": 0, "missed": 0, "fp_duplicate": 0} for c in range(10)}
    for name, rec in sorted(data["images"].items()):
        w, h = rec["width"], rec["height"]
        gts = load_labels(labels_dir / (Path(name).stem + ".txt"), w, h)
        preds = sorted([p for p in rec["preds"] if p["conf"] >= conf], key=lambda p: -p["conf"])
        used = [False] * len(gts)
        for p in preds:
            per[p["name"]]["pred"] += 1
            ious = [iou_xyxy(p["xyxy"], g["xyxy"]) for g in gts]
            chosen = next((i for i in sorted(range(len(gts)), key=lambda i: -ious[i]) if not used[i] and ious[i] >= iou_thr), None)
            if chosen is not None:
                used[chosen] = True
                if gts[chosen]["cls"] == p["cls"]:
                    per[p["name"]]["tp"] += 1
                else:
                    per[p["name"]]["fp"] += 1
                    per[str(gts[chosen]["cls"])]["misclassified"] += 1
            else:
                per[p["name"]]["fp"] += 1
                if any(used[i] and ious[i] >= iou_thr for i in range(len(gts))):
                    per[p["name"]]["fp_duplicate"] += 1
        for gi, g in enumerate(gts):
            per[str(g["cls"])]["gt"] += 1
            if not used[gi]:
                per[str(g["cls"])]["missed"] += 1
    tot = {k: sum(v[k] for v in per.values()) for k in ["gt", "pred", "tp", "fp", "fn", "misclassified", "missed", "fp_duplicate"]}
    tot["fn"] = tot["misclassified"] + tot["missed"]
    tot["precision"] = tot["tp"] / max(1, tot["tp"] + tot["fp"])
    tot["recall"] = tot["tp"] / max(1, tot["gt"])
    tot["f1"] = 2 * tot["precision"] * tot["recall"] / max(1e-9, tot["precision"] + tot["recall"])
    return tot, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--anchor", type=float, default=0.25, help="F1 与最高值差≤0.002 时取最接近此阈值的 conf")
    args = ap.parse_args()
    import json
    data = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    labels_dir = Path(args.labels)
    rows = []
    for i in range(1, 15):
        conf = round(i * 0.05, 2)
        tot, _ = match(data, labels_dir, conf, args.iou)
        rows.append({"conf": conf, **{k: tot[k] for k in ["gt", "pred", "tp", "fp", "fn", "misclassified", "missed", "fp_duplicate"]},
                     **{k: round(tot[k], 4) for k in ["precision", "recall", "f1"]}})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    best = max(r["f1"] for r in rows)
    near = [r for r in rows if r["f1"] >= best - 0.002]
    chosen = min(near, key=lambda r: abs(r["conf"] - args.anchor))
    print("best F1", best, "chosen", chosen["conf"], chosen["f1"], "TP", chosen["tp"], "FP", chosen["fp"], "FN", chosen["fn"])
    for r in rows:
        print(r["conf"], r["tp"], r["fp"], r["fn"], r["misclassified"], r["f1"])


if __name__ == "__main__":
    main()
