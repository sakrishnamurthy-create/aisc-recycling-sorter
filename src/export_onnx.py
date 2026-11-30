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
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) and classes.json")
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
