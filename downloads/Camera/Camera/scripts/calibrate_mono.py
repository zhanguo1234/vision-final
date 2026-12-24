#!/usr/bin/env python3
"""Estimate monocular camera intrinsics and distortion from chessboard images."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images/mono")
    ap.add_argument("--cols", type=int, default=8, help="Inner corners per row")
    ap.add_argument("--rows", type=int, default=8, help="Inner corners per column")
    ap.add_argument("--square-mm", type=float, required=True,
                    help="Measured chessboard square size in millimetres")
    ap.add_argument("--out", default="results/mono_calibration.npz")
    args = ap.parse_args()

    image_paths = sorted(
        p for p in Path(args.images).iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.images}")

    pattern = (args.cols, args.rows)
    obj_template = np.zeros((args.rows * args.cols, 3), np.float32)
    obj_template[:, :2] = (
        np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm
    )

    object_points, image_points, used = [], [], []
    image_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"SKIP unreadable: {path.name}")
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = gray.shape[::-1]
        if image_size is None:
            image_size = current_size
        if current_size != image_size:
            print(f"SKIP size mismatch: {path.name} {current_size} != {image_size}")
            continue

        found, corners = cv2.findChessboardCorners(
            gray, pattern,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            print(f"NO CORNERS: {path.name}")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(obj_template.copy())
        image_points.append(corners)
        used.append(path.name)
        print(f"OK: {path.name}")

    if len(used) < 5:
        raise SystemExit(
            f"Only {len(used)} valid images. Capture more varied, sharp views first."
        )

    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )

    per_image = []
    for i, obj in enumerate(object_points):
        projected, _ = cv2.projectPoints(obj, rvecs[i], tvecs[i], K, D)
        error = cv2.norm(image_points[i], projected, cv2.NORM_L2) / np.sqrt(len(projected))
        per_image.append({"image": used[i], "reprojection_rms_px": float(error)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, camera_matrix=K, dist_coeffs=D, rms=float(rms),
        image_size=np.array(image_size), cols=args.cols, rows=args.rows,
        square_mm=args.square_mm, rvecs=np.array(rvecs, dtype=object),
        tvecs=np.array(tvecs, dtype=object)
    )
    report = {
        "valid_images": len(used),
        "image_size_px": list(image_size),
        "pattern_inner_corners": [args.cols, args.rows],
        "square_size_mm": args.square_mm,
        "rms_px": float(rms),
        "camera_matrix_K": K.tolist(),
        "distortion_D": D.reshape(-1).tolist(),
        "per_image_reprojection": per_image,
        "note": "Use real captured images; inspect per-image residuals and undistorted views."
    }
    out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nCalibration complete")
    print(f"Valid images: {len(used)} / {len(image_paths)}")
    print(f"RMS: {rms:.6f} px")
    print("K =\n", K)
    print("D =", D.reshape(-1))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
