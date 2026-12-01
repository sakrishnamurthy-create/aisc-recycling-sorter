# AISC Smart Recycling Sorter

AI-powered recycling sorter that classifies waste images into 4 material
classes (plastic, paper, glass, metal) in real time, built for AISC's
product competition (Dec 2, 2026).

Team: Sanjit Krishnamurthy (lead, AI/ML), Samuel Kidane (ML/CV), Micah Zahir
(sorting mechanism), Wilson Lo (data pipeline), Ria Kanwar (pitch/demo).

## Project status

See the project charter for full scope, success criteria, and risks.
Working backward from the Dec 2 presentation with 13 days from Nov 19:

| Deliverable | Target |
|---|---|
| Dataset collected/labeled (4 classes) | done — `prepare_data.py` run on TrashNet, 1,987 images split 70/15/15 |
| Training pipeline built and validated end-to-end | done — see "Training status" below |
| First classifier trained and evaluated to the 85% bar | this week, on a laptop that can reach `download.pytorch.org` |
| Sorting mechanism (simulated first, physical if time allows) | Nov 24 |
| Pitch deck drafted | Nov 28 |
| Dry run / rehearsal | Nov 30 |
| AISC product competition presentation | Dec 2 |

### Training status

`train.py` has been run end-to-end and works correctly: data loads, the
model trains, checkpoints save, and held-out test accuracy is reported.
The run that validated this was trained from scratch (no pretrained
ImageNet weights available in that environment) for 6 epochs and reached
**62.5% test accuracy** — proof the pipeline is correct, not the
submission number.

`build_model()` auto-detects this: if it can reach `download.pytorch.org`
it uses pretrained MobileNetV2 (the intended path). If it can't, it falls
back to training the whole network from scratch and prints a warning. On a
normal laptop the pretrained path is used automatically, no flags needed.
Check the output for no "Could not download pretrained weights" line.

## Quick start (new machine)

```bash
git clone https://github.com/sakrishnamurthy-create/aisc-recycling-sorter.git
cd aisc-recycling-sorter
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/prepare_data.py --out data/
python src/train.py --data data/ --out models/classifier.pt
python src/infer.py --model models/classifier.pt --webcam
```

`data/` and `models/` are not in git, so every machine runs the prepare
and train steps itself. On Mac, approve the camera prompt for Terminal
the first time, then restart Terminal.

## 1. Prepare the dataset

Downloads TrashNet and filters it to the 4 target classes, then splits
70/15/15 into train/val/test:

```bash
python src/prepare_data.py --out data/
```

Splits are assigned by a hash of each file name, so adding photos later
never moves an existing image between train/val/test. Re-running always
starts from clean split folders.

### 1b. Add your own webcam photos (biggest live-demo accuracy boost)

TrashNet is lab-lit objects on a white board. The live demo sees hands,
rooms, and laptop-camera lighting. Photos taken with the same camera and
guide box as the demo close that gap:

```bash
python src/capture.py
```

In the window: `1` glass, `2` metal, `3` paper, `4` plastic saves the box
as that class. `n` starts the next physical item, `q` quits. Aim for 30+
different items per class, 5 to 10 shots each from different angles and
distances. All shots of one item are tagged together so they always land
in the same split (no near-duplicates in both train and test). Then:

```bash
python src/prepare_data.py --out data/ --skip-download
python src/train.py --data data/ --out models/classifier.pt
```

## 2. Train the classifier

```bash
python src/train.py --data data/ --out models/classifier.pt
```

Two stages on the pretrained path:
1. **Head only** (`--epochs`, default 10): backbone frozen, only the new
   4-class layer trains.
2. **Fine-tune** (`--finetune-epochs`, default 8): the last 4 MobileNet
   blocks unfreeze and train at a 10x lower learning rate, adapting
   high-level features to trash. Set `--finetune-epochs 0` to skip.

Also: augmentation tuned to webcam conditions (angle, distance, lighting,
blur), label smoothing, and frozen BatchNorm layers held fixed so the
pretrained features don't drift. The best checkpoint across both stages
is saved. At the end it prints test accuracy with and without flip TTA,
per-class accuracy, and a confusion matrix, so you can see which material
is weakest. Results also go to `models/classifier.history.json`.

## 3. Run the end-to-end demo

Single image:

```bash
python src/infer.py --model models/classifier.pt --image some_photo.jpg
```

Live webcam (the actual competition demo path — camera feed →
classification → simulated sorting action):

```bash
python src/infer.py --model models/classifier.pt --webcam
```

Recorded video (backup plan if the webcam acts up on demo day):

```bash
python src/infer.py --model models/classifier.pt --video demo.mp4
```

How the live path stays accurate:
- Only the green center box is classified, matching how training photos
  are framed. Hold the item inside it. `--box 0.8` makes it bigger,
  `--full-frame` turns it off.
- Each frame is averaged with its mirror image, and predictions are
  averaged over the last 6 frames, so one bad frame can't flip the label.
- The sorter fires once per item, after 5 stable confident readings in a
  row, and won't re-fire while the same item stays in view. Remove the
  item (or show a different one) to sort the next.
- Below `--conf-threshold` (default 0.6) the label shows as "unsure" and
  nothing is sorted. There's no "empty" class, so an empty table just
  stays unsure.

Other flags: `--camera 1` for an external webcam, `--no-display` to run
without a window (prints sort events only).

`src/sorter_sim.py` is the simulated sorting mechanism (prints/logs
which bin each item routes to). If Micah gets a physical sorter working,
it's designed to be swapped in without touching `infer.py` — see the
`PhysicalSorter` stub in that file.

## 4. Website (Vercel)

`web/` is a static website version of the demo. The model runs in the
visitor's browser with ONNX Runtime Web, so there's no server, and camera
video never leaves the device. It has live camera, video file, and photo
upload modes, the same center box / smoothing / sort-once logic as
`infer.py`, animated bins, a sort log, and sliders for the confidence
threshold and box size. Preprocessing is an exact port of the Pillow
resize used in training, and was checked to give the same probabilities
as `infer.py` on 60 test photos.

**Live site**: https://aisc-recycling-sorter.vercel.app (anyone with the link).

**Install it as an app** (works offline after the first open):
- Chrome or Edge (Mac, Windows, Chromebook): click **Install app** in the page header, or the install icon at the right of the address bar.
- Safari on Mac: File > Add to Dock.
- iPhone or iPad: Share > Add to Home Screen. Android: menu > Install app.

**Put the trained model on the site** (after `train.py`, on your laptop):

```bash
python src/export_onnx.py --model models/classifier.pt --out web/public
git add -A web/public
git commit -m "Deploy trained model to the website"
git push
```

The export checks that the ONNX file matches PyTorch before you deploy it,
and writes `model-info.json` with the model's test accuracy (shown on the
site). It replaces the placeholder deployed now: a small CNN trained from
scratch in a sandbox without pretrained weights (76% test accuracy,
labeled "Demo model" on the page).
Until a model is committed the site shows a "No model deployed" notice.

**Vercel settings**: import this repo, set **Root Directory** to `web`,
Framework Preset "Other", no build command. `web/vercel.json` serves the
`web/public` folder. Every push to `main` redeploys.

**Try it locally**: `python -m http.server 8000 -d web/public`, then open
http://localhost:8000 (camera access works on localhost and HTTPS only).

## Repo layout

```
src/
  prepare_data.py   # TrashNet download + split, or organize your own photos
  train.py           # transfer-learning classifier training
  infer.py           # image / webcam / video inference + sorting demo
  capture.py         # collect your own webcam training photos
  sorter_sim.py      # simulated (and stubbed physical) sorting mechanism
  export_onnx.py     # export the trained model for the website
web/
  vercel.json        # Vercel config (Root Directory = web)
  public/            # the static site: index.html, app.js, logic.js, style.css
data/                # created by prepare_data.py (gitignored, regenerate locally)
models/              # trained checkpoints (gitignored — too big for git)
```

## Open items

- Run `train.py` on a laptop (not a locked-down sandbox) so pretrained
  weights download and the real submission checkpoint gets a fair shot
  at the 85% bar.
- Decide now whether the sorting mechanism is simulated-only or
  physical+simulated fallback — don't leave this decision for later.
- Supplement TrashNet with team-collected photos for better real-world
  accuracy (TrashNet alone may not generalize to competition lighting
  and camera setup).
