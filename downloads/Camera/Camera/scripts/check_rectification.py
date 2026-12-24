#!/usr/bin/env python3
"""Apply saved stereo rectification maps and draw horizontal guide lines."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="results/stereo_calibration.npz")
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--save", default="results/rectified_check.png")
    args = ap.parse_args()

    data = np.load(args.calib, allow_pickle=True)
    left, right = cv2.imread(args.left), cv2.imread(args.right)
    if left is None or right is None:
        raise SystemExit("Could not read left/right image.")
    if left.shape != right.shape:
        raise SystemExit("Left and right image sizes differ.")

    h, w = left.shape[:2]
    size = (w, h)
    K1, D1 = data["K1"], data["D1"]
    K2, D2 = data["K2"], data["D2"]
    R1, R2, P1, P2 = data["R1"], data["R2"], data["P1"], data["P2"]

    map1x, map1y = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1, size, cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2, size, cv2.CV_32FC1
    )
    left_rect = cv2.remap(left, map1x, map1y, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right, map2x, map2y, cv2.INTER_LINEAR)

    canvas = cv2.hconcat([left_rect, right_rect])
    for y in range(40, h, 40):
        cv2.line(canvas, (0, y), (2 * w - 1, y), (40, 220, 80), 1)
    out = Path(args.save)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    cv2.imshow("Rectification Check - horizontal guide lines", canvas)
    print(f"Saved: {out}")
    print("Inspect whether corresponding chessboard corners lie on the same horizontal rows.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
