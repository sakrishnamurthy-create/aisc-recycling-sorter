"""
Collect your own training photos with the same webcam and guide box the
live demo uses. This is the single biggest accuracy boost for the live
demo: TrashNet is lab photos on a white board, and the model does best
on images that look like what it will actually see.

Usage:
    python src/capture.py            # saves into data/raw/<class>/

Controls (in the preview window):
    1 = glass   2 = metal   3 = paper   4 = plastic   -> save the box as that class
    n = next item (start a new physical object)
    q = quit

Tips: aim for 30+ different items per class. For each item, press n, then
save 5 to 10 shots while turning it and moving it closer and farther. Vary
the background and lighting between items. Photos of one item are tagged
together, so prepare_data.py keeps them all in the same split and the test
score isn't inflated by near-duplicate shots.

After capturing, rebuild the splits and retrain:
    python src/prepare_data.py --out data/ --skip-download
    python src/train.py --data data/ --out models/classifier.pt
"""
import argparse
import time
from pathlib import Path

import cv2

from infer import center_box, open_capture

KEYS = {ord("1"): "glass", ord("2"): "metal", ord("3"): "paper", ord("4"): "plastic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw", type=Path)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--box", type=float, default=0.6, help="same as infer.py --box")
    args = ap.parse_args()

    session = time.strftime("%m%d%H%M%S")  # keeps item IDs unique across sessions/laptops
    item, shot = 1, 0
    counts = {c: len(list((args.out / c).glob("*.jpg"))) for c in KEYS.values()}
    cap, frame = open_capture(args.camera)
    print("Capture running. 1 glass, 2 metal, 3 paper, 4 plastic, n next item, q quit.")
    try:
        while True:
            if frame is None:
                ok, frame = cap.read()
                if not ok:
                    frame = None
                    time.sleep(0.05)
                    continue
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = center_box(h, w, args.box)
            crop = frame[y0:y1, x0:x1].copy()

            view = frame.copy()
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(view, f"item #{item}  shots {shot}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            summary = "  ".join(f"{c} {n}" for c, n in counts.items())
            cv2.putText(view, summary, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Capture training photos", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                item, shot = item + 1, 0
            elif key in KEYS:
                cls = KEYS[key]
                dest = args.out / cls
                dest.mkdir(parents=True, exist_ok=True)
                # Name = group key ("cap_<session>-<item>") + "_" + shot number.
                path = dest / f"cap_{session}-{item:03d}_{shot:02d}.jpg"
                cv2.imwrite(str(path), crop)
                shot += 1
                counts[cls] += 1
                print(f"saved {path}")
            frame = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
