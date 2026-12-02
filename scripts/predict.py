"""Classify one MRI image from the command line and save a Grad-CAM overlay.

    python scripts/predict.py path/to/mri.jpg --out gradcam.jpg
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain_app.inference import TumorClassifier  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--model", default=os.environ.get("MODEL_PATH", "models/final_model.keras"))
    p.add_argument("--out", default=None, help="Where to write the Grad-CAM overlay (JPEG)")
    args = p.parse_args()

    result = TumorClassifier(args.model).predict(Path(args.image).read_bytes(), with_heatmap=bool(args.out))
    print(f"Prediction: {result.label}  Confidence: {result.confidence * 100:.2f}%")
    if args.out and result.heatmap_jpeg_b64:
        import base64

        Path(args.out).write_bytes(base64.b64decode(result.heatmap_jpeg_b64))
        print(f"Grad-CAM overlay written to {args.out}")


if __name__ == "__main__":
    main()
