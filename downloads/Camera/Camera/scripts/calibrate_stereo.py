#!/usr/bin/env python3
"""Calibrate an SBS stereo camera from paired left/right chessboard images.

Important: inspect corner ordering first. The --right-order option applies a
manual permutation to right-image corner grids; it does not infer the correct
physical correspondence automatically.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def reorder_right(corners, cols, rows, order):
    grid = corners.reshape(rows, cols, 2)
    if order == "flip_h":
        grid = np.flip(grid, axis=1)
    elif order == "flip_v":
        grid = np.flip(grid, axis=0)
    elif order == "rotate180":
        grid = np.flip(np.flip(grid, axis=0), axis=1)
    return np.ascontiguousarray(grid.reshape(-1, 1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images/stereo")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--right-order",
                    choices=["normal", "flip_h", "flip_v", "rotate180"],
                    required=True)
    ap.add_argument("--out", default="results/stereo_calibration.npz")
    args = ap.parse_args()

    root = Path(args.images)
    left_dir, right_dir = root / "left", root / "right"
    left_paths = sorted(left_dir.glob("left_*.png"))
    if not left_paths:
        raise SystemExit(f"No left_*.png images found in {left_dir}")

    pattern = (args.cols, args.rows)
    obj_template = np.zeros((args.rows * args.cols, 3), np.float32)
    obj_template[:, :2] = (
        np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm
    )
    objpoints, img_l, img_r, valid = [], [], [], []
    image_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    for lp in left_paths:
        suffix = lp.name.replace("left_", "", 1)
        rp = right_dir / f"right_{suffix}"
        if not rp.exists():
            print(f"SKIP missing pair: {lp.name}")
            continue
        left, right = cv2.imread(str(lp)), cv2.imread(str(rp))
        if left is None or right is None or left.shape != right.shape:
            print(f"SKIP unreadable or size mismatch: {lp.name}")
            continue
        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        size = gray_l.shape[::-1]
        if image_size is None:
            image_size = size
        if size != image_size:
            print(f"SKIP image-size mismatch: {lp.name}")
            continue

        found_l, corners_l = cv2.findChessboardCorners(
            gray_l, pattern,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        found_r, corners_r = cv2.findChessboardCorners(
            gray_r, pattern,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not (found_l and found_r):
            print(f"NO CORNERS: {lp.name}")
            continue

        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
        corners_r = reorder_right(corners_r, args.cols, args.rows, args.right_order)

        objpoints.append(obj_template.copy())
        img_l.append(corners_l)
        img_r.append(corners_r)
        valid.append(lp.name)
        print(f"OK: {lp.name}")

    if len(valid) < 5:
        raise SystemExit(f"Only {len(valid)} valid pairs; capture more varied pairs.")

    rms_l, K1, D1, rv1, tv1 = cv2.calibrateCamera(
        objpoints, img_l, image_size, None, None
    )
    rms_r, K2, D2, rv2, tv2 = cv2.calibrateCamera(
        objpoints, img_r, image_size, None, None
    )
    stereo_rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, img_l, img_r, K1, D1, K2, D2, image_size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
    )
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T
    )
    baseline_mm = float(np.linalg.norm(T))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
        R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        roi1=np.array(roi1), roi2=np.array(roi2),
        image_size=np.array(image_size), stereo_rms=float(stereo_rms),
        mono_rms_left=float(rms_l), mono_rms_right=float(rms_r),
        baseline_mm=baseline_mm, right_order=args.right_order
    )
    report = {
        "valid_pairs": len(valid),
        "image_size_px_per_eye": list(image_size),
        "pattern_inner_corners": [args.cols, args.rows],
        "square_size_mm": args.square_mm,
        "right_corner_order_transform": args.right_order,
        "left_mono_rms_px": float(rms_l),
        "right_mono_rms_px": float(rms_r),
        "stereo_rms_px": float(stereo_rms),
        "baseline_from_T_mm": baseline_mm,
        "T": T.reshape(-1).tolist(),
        "note": "Verify corner correspondence, physical baseline, rectification and known-distance tests."
    }
    out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nStereo calibration complete")
    print(f"Valid pairs: {len(valid)} / {len(left_paths)}")
    print(f"Left mono RMS:  {rms_l:.6f} px")
    print(f"Right mono RMS: {rms_r:.6f} px")
    print(f"Stereo RMS:     {stereo_rms:.6f} px")
    print(f"Baseline ||T||: {baseline_mm:.3f} mm")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
