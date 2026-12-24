#!/usr/bin/env python3
"""Capture monocular chessboard images on Windows or Linux."""
import argparse
from pathlib import Path
import cv2


def camera_arg(value):
    return int(value) if value.isdigit() else value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="Camera index (0) or device path")
    ap.add_argument("--out", default="images/mono", help="Output directory")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    existing = list(out.glob("mono_*.png"))
    count = len(existing)

    cap = cv2.VideoCapture(camera_arg(args.camera))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera: {args.camera}")

    print("SPACE: save image | Q / ESC: quit")
    print(f"Output: {out.resolve()}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame read failed.")
                break
            preview = frame.copy()
            cv2.putText(preview, "SPACE: capture   Q/ESC: quit",
                        (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (30, 220, 190), 2, cv2.LINE_AA)
            cv2.imshow("Monocular Calibration Capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                count += 1
                path = out / f"mono_{count:04d}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved: {path}")
            elif key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
