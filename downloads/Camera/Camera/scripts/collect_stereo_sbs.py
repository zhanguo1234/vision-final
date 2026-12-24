#!/usr/bin/env python3
"""Capture synchronized side-by-side (SBS) stereo frames on a PC."""
import argparse
from pathlib import Path
import cv2


def camera_arg(value):
    return int(value) if value.isdigit() else value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="Camera index or device path")
    ap.add_argument("--out", default="images/stereo")
    ap.add_argument("--width", type=int, default=2560)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--split-x", type=int, default=1280,
                    help="Column where the right image begins")
    args = ap.parse_args()

    out = Path(args.out)
    left_dir, right_dir = out / "left", out / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_arg(args.camera))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera: {args.camera}")

    count = len(list(left_dir.glob("left_*.png")))
    print("SPACE: save synchronized pair | Q / ESC: quit")
    print(f"Expected SBS frame: {args.width}x{args.height}; split at x={args.split_x}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame read failed.")
                break
            h, w = frame.shape[:2]
            if args.split_x <= 0 or args.split_x >= w:
                raise SystemExit(f"Invalid split-x={args.split_x} for frame width {w}")
            if args.split_x * 2 > w:
                raise SystemExit(
                    f"Frame width {w} is too small for two {args.split_x}-pixel eyes."
                )
            left = frame[:, :args.split_x]
            right = frame[:, args.split_x:args.split_x * 2]
            preview = cv2.hconcat([
                cv2.resize(left, (480, 270)),
                cv2.resize(right, (480, 270))
            ])
            cv2.putText(preview, "LEFT", (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (30, 220, 190), 2)
            cv2.putText(preview, "RIGHT", (492, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (30, 220, 190), 2)
            cv2.imshow("Stereo SBS Capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                count += 1
                lp = left_dir / f"left_{count:04d}.png"
                rp = right_dir / f"right_{count:04d}.png"
                cv2.imwrite(str(lp), left)
                cv2.imwrite(str(rp), right)
                print(f"Saved pair {count:04d}")
            elif key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
