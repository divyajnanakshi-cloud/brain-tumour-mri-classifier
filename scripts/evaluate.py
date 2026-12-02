"""Evaluate a trained model on a test folder laid out as ``<test-dir>/<class>/*.jpg``.

    python scripts/evaluate.py --test-dir data/tumorous_and_nontumorous/test
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--model", default=os.environ.get("MODEL_PATH", "models/final_model.keras"))
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    import numpy as np
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    test = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        args.test_dir, target_size=(240, 240), batch_size=args.batch_size,
        class_mode="categorical", shuffle=False, color_mode="rgb",
    )
    model = load_model(args.model)
    loss, acc = model.evaluate(test, verbose=1)
    print(f"Test loss: {loss:.4f}  Test accuracy: {acc * 100:.2f}%")

    preds = np.argmax(model.predict(test, verbose=0), axis=1)
    names = {v: k for k, v in test.class_indices.items()}
    cm = np.zeros((len(names), len(names)), dtype=int)
    for t, pr in zip(test.classes, preds):
        cm[t, pr] += 1
    print("Confusion matrix (rows = true, cols = predicted):", [names[i] for i in range(len(names))])
    print(cm)


if __name__ == "__main__":
    main()
