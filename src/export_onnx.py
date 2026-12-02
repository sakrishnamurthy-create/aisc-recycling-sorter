"""
Export the trained classifier for the website.

The website (web/) runs the model directly in the visitor's browser with
onnxruntime-web, so it needs the model in ONNX format plus the class list.

Usage (after train.py):
    python src/export_onnx.py --model models/classifier.pt --out web/public

Writes web/public/model.onnx and web/public/classes.json, then checks that
the ONNX model gives the same probabilities as the PyTorch one.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from infer import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/classifier.pt", type=Path)
    ap.add_argument("--out", default="web/public", type=Path)
    ap.add_argument("--label", help="text the website shows for this model (default: from training history)")
    ap.add_argument("--split-mb", type=float, default=0,
                    help="also split model.onnx into parts of this many MB (for upload size limits)")
    args = ap.parse_args()

    device = torch.device("cpu")
    model, classes = load_model(args.model, device)
    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / "model.onnx"

    dummy = torch.randn(2, 3, 224, 224)
    export_kwargs = dict(
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:  # newer PyTorch: use the classic exporter so we get one self-contained file
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:  # older PyTorch has no dynamo argument
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    (args.out / "classes.json").write_text(json.dumps(classes))

    # model-info.json: what the website shows about this model, taken from
    # the training history train.py saved next to the checkpoint.
    info = {"label": "Model loaded", "demo": False}
    hist_path = args.model.with_suffix(".history.json")
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        acc = hist.get("test_acc_tta", hist.get("test_acc"))
        if acc is not None:
            info["label"] = f"Model loaded ({acc:.0%} on our test set)"
        if hist.get("pretrained") is False or (acc is not None and acc < 0.85):
            info["demo"] = True
    if args.label:
        info["label"] = args.label
    # Remove parts left over from an earlier split export.
    for old in args.out.glob("model.onnx.part*"):
        old.unlink()
    if args.split_mb:
        # Split into pieces for upload tools with a per-file size cap. The
        # website reassembles them byte for byte from the list in model-info.json.
        data, step = onnx_path.read_bytes(), int(args.split_mb * 1024 * 1024)
        info["parts"] = []
        for i in range(0, len(data), step):
            name = f"model.onnx.part{i // step}"
            (args.out / name).write_bytes(data[i:i + step])
            info["parts"].append(name)
    (args.out / "model-info.json").write_text(json.dumps(info))
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB), classes.json, "
          f"model-info.json ({info['label']})")
    print(f"Classes: {classes}")

    # Sanity check: ONNX output must match PyTorch.
    try:
        import onnxruntime as ort
    except ImportError:
        print("(pip install onnxruntime to run the PyTorch vs ONNX check)")
        return
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = model(x).softmax(1).numpy()
    sess = ort.InferenceSession(str(onnx_path))
    logits = sess.run(None, {"input": x.numpy()})[0]
    got = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    diff = float(np.abs(ref - got).max())
    print(f"Max probability difference PyTorch vs ONNX: {diff:.2e}",
          "OK" if diff < 1e-4 else "MISMATCH, do not deploy this file")


if __name__ == "__main__":
    main()
