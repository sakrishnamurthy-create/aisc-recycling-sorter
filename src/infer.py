"""
End-to-end demo: camera feed, video file, or single image -> classification ->
simulated sorting action.

This is the script to run live at the AISC product competition if the
team goes with (or falls back to) a simulated sorter instead of a
physical one, per the charter's risk note ("a software or simulated
fallback should be ready early, not as a last resort").

Usage:
    # single image
    python src/infer.py --model models/classifier.pt --image path/to/photo.jpg

    # live webcam demo (press 'q' to quit)
    python src/infer.py --model models/classifier.pt --webcam

    # pre-recorded video (demo-day backup if the webcam misbehaves)
    python src/infer.py --model models/classifier.pt --video demo.mp4

How the live video path stays accurate:
  * Only the center guide box is classified, not the whole frame. The
    training photos (TrashNet) are one object filling the frame, so
    cropping to where the item is held removes background clutter that
    otherwise confuses the model.
  * Each frame is classified twice (original + mirrored) and averaged.
  * Predictions are averaged over the last several frames, so one blurry
    or badly lit frame can't flip the label.
  * The sorter fires once per item, only after the prediction has been
    stable for several frames in a row, instead of every interval.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from sorter_sim import SimulatedSorter

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_tfms = transforms.Compose(
    [
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


def load_model(model_path: Path, device: torch.device):
    ckpt = torch.load(model_path, map_location=device)
    classes = ckpt["classes"]
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, classes


def predict_probs(model, device, pil_img) -> torch.Tensor:
    """Class probabilities for one image, averaged over the image and its
    horizontal mirror (cheap test-time augmentation)."""
    x = eval_tfms(pil_img.convert("RGB")).unsqueeze(0)
    batch = torch.cat([x, torch.flip(x, dims=[3])]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1).mean(dim=0)
    return probs.cpu()


def classify_pil_image(model, classes, device, pil_img) -> tuple[str, float]:
    probs = predict_probs(model, device, pil_img)
    idx = int(probs.argmax())
    return classes[idx], float(probs[idx])


def run_on_image(model, classes, device, image_path: Path, sorter: SimulatedSorter):
    img = Image.open(image_path)
    probs = predict_probs(model, device, img)
    ranked = sorted(zip(classes, probs.tolist()), key=lambda t: -t[1])
    label, conf = ranked[0]
    print(f"{image_path.name}: {label} (confidence {conf:.1%})")
    print("  " + "  ".join(f"{c} {p:.0%}" for c, p in ranked))
    sorter.sort(label, conf)


def center_box(h: int, w: int, frac: float):
    """Square box centered in the frame, side = frac * shorter edge."""
    side = int(min(h, w) * frac)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return x0, y0, x0 + side, y0 + side


class LiveClassifier:
    """Turns a stream of frames into stable, one-per-item sort decisions."""

    def __init__(self, model, classes, device, sorter, conf_threshold=0.6,
                 window=6, stable_needed=5, box_frac=0.6, full_frame=False):
        self.model, self.classes, self.device = model, classes, device
        self.sorter = sorter
        self.conf_threshold = conf_threshold
        self.history = deque(maxlen=window)  # recent probability vectors
        self.stable_needed = stable_needed
        self.box_frac = box_frac
        self.full_frame = full_frame
        self.streak_label, self.streak = None, 0
        self.armed = True  # ready to sort the next item
        self.sorted_label = None  # label of the item currently being held, once sorted
        self.label, self.conf = "-", 0.0
        self.smoothed = None
        self.last_sorted = None  # (label, bin, time) for the on-screen banner

    def crop(self, frame_bgr):
        if self.full_frame:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = center_box(h, w, self.box_frac)
        return frame_bgr[y0:y1, x0:x1]

    def update(self, frame_bgr):
        """Classify one frame and maybe fire the sorter. Returns the bin name
        if an item was sorted on this frame, else None."""
        rgb = self.crop(frame_bgr)[:, :, ::-1].copy()  # BGR -> RGB
        probs = predict_probs(self.model, self.device, Image.fromarray(rgb))
        self.history.append(probs)
        self.smoothed = torch.stack(list(self.history)).mean(dim=0)
        idx = int(self.smoothed.argmax())
        self.label, self.conf = self.classes[idx], float(self.smoothed[idx])

        confident = self.conf >= self.conf_threshold
        if not confident:
            # Item removed or unclear: reset, ready for the next one.
            self.streak_label, self.streak = None, 0
            self.armed, self.sorted_label = True, None
            return None
        if self.label == self.streak_label:
            self.streak += 1
        else:
            self.streak_label, self.streak = self.label, 1
        if self.label != self.sorted_label:
            self.armed = True  # a different item (or the label truly changed)

        if self.armed and self.streak >= self.stable_needed:
            bin_name = self.sorter.sort(self.label, self.conf)
            self.last_sorted = (self.label, bin_name, time.time())
            self.armed, self.sorted_label = False, self.label  # don't re-sort it
            return bin_name
        return None


def draw_overlay(frame, live: LiveClassifier):
    import cv2

    h, w = frame.shape[:2]
    confident = live.conf >= live.conf_threshold
    if not live.full_frame:
        x0, y0, x1, y1 = center_box(h, w, live.box_frac)
        color = (0, 255, 0) if confident else (0, 200, 255)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        cv2.putText(frame, "hold item inside the box", (x0, y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    text = f"{live.label} ({live.conf:.0%})" if confident \
        else f"unsure ({live.label}? {live.conf:.0%})"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if live.smoothed is not None:  # per-class confidence bars
        for i, (cls, p) in enumerate(zip(live.classes, live.smoothed.tolist())):
            y = 70 + i * 24
            cv2.rectangle(frame, (20, y), (20 + int(150 * p), y + 16), (255, 200, 0), -1)
            cv2.putText(frame, f"{cls} {p:.0%}", (180, y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if live.last_sorted and time.time() - live.last_sorted[2] < 2.5:
        msg = f"SORTED -> {live.last_sorted[1]}"
        cv2.putText(frame, msg, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)


def open_capture(source):
    import cv2

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        what = f"webcam (index {source})" if isinstance(source, int) else f"video {source}"
        raise RuntimeError(f"Could not open {what}. Check camera permissions or the file path.")

    # Right after permission is granted (or on some drivers generally), the
    # camera can take a moment to warm up: the first few reads may fail
    # even though the device opened. Retry briefly instead of exiting.
    deadline = time.time() + 5.0
    ok, frame = cap.read()
    while not ok and isinstance(source, int) and time.time() < deadline:
        time.sleep(0.2)
        ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(
            "Opened the source but never got a frame. If this is the webcam, close "
            "other apps using it and check System Settings > Privacy & Security > Camera."
        )
    return cap, frame


def run_on_stream(live: LiveClassifier, source, display=True, infer_every_s=0.15):
    import cv2

    is_webcam = isinstance(source, int)
    cap, frame = open_capture(source)
    print("Live demo running." + (" Press 'q' in the preview window to quit." if display else ""))
    last_infer, failures = 0.0, 0
    try:
        while True:
            if frame is None:
                ok, frame = cap.read()
                if not ok:
                    frame = None
                    if not is_webcam:
                        break  # end of video file
                    failures += 1
                    if failures > 30:
                        print("Lost the camera feed (no frames for a while). Stopping.")
                        break
                    time.sleep(0.1)
                    continue
            failures = 0
            # Webcam: throttle so the preview stays smooth. Video file: every frame.
            if not is_webcam or time.time() - last_infer >= infer_every_s:
                live.update(frame)
                last_infer = time.time()
            if display:
                draw_overlay(frame, live)
                cv2.imshow("Smart Recycling Sorter - live demo", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame = None  # fetch a fresh frame next loop
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/classifier.pt", type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="classify a single image file")
    src.add_argument("--webcam", action="store_true", help="run the live webcam demo")
    src.add_argument("--video", type=Path, help="run the demo on a recorded video file")
    ap.add_argument("--camera", type=int, default=0, help="webcam index if you have several")
    ap.add_argument(
        "--conf-threshold", type=float, default=0.6,
        help="below this confidence, route to the 'uncertain' bin instead of guessing",
    )
    ap.add_argument("--box", type=float, default=0.6,
                    help="guide box size as a fraction of the frame's shorter edge")
    ap.add_argument("--full-frame", action="store_true",
                    help="classify the whole frame instead of the center box")
    ap.add_argument("--no-display", action="store_true",
                    help="no preview window, just print sort events (testing)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(args.model, device)
    sorter = SimulatedSorter(classes, conf_threshold=args.conf_threshold)

    if args.image:
        run_on_image(model, classes, device, args.image, sorter)
        return
    live = LiveClassifier(model, classes, device, sorter,
                          conf_threshold=args.conf_threshold,
                          box_frac=args.box, full_frame=args.full_frame)
    source = args.camera if args.webcam else str(args.video)
    run_on_stream(live, source, display=not args.no_display)


if __name__ == "__main__":
    main()
