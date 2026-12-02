"""Train the VGG19 brain-tumour classifier end to end (script version of the notebook).

Expects the raw dataset as ``<raw-dir>/yes`` (tumour) and ``<raw-dir>/no`` (no tumour).

    python scripts/train.py --raw-dir data/raw --work-dir data --output models/final_model.keras
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.model import build_model, callbacks, unfreeze_last  # noqa: E402
from training.preprocessing import (  # noqa: E402
    augment_folder,
    copy_split,
    crop_folder_in_place,
    list_images,
    split_files,
)

IMG_SIZE = (240, 240)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True, help="Folder containing yes/ and no/ MRI images")
    p.add_argument("--work-dir", default="data", help="Where augmented and split data are written")
    p.add_argument("--output", default="models/final_model.keras", help="Final model path")
    p.add_argument("--aug-yes", type=int, default=6, help="Augmented copies per tumour image")
    p.add_argument("--aug-no", type=int, default=9, help="Augmented copies per non-tumour image")
    p.add_argument("--epochs-head", type=int, default=20, help="Phase 1 epochs (frozen backbone)")
    p.add_argument("--epochs-finetune", type=int, default=10, help="Phase 2 epochs (fine-tuning)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-prep", action="store_true", help="Reuse an existing split in work-dir")
    return p.parse_args()


def prepare_data(args: argparse.Namespace) -> Path:
    """Augment, crop and split the raw dataset. Returns the split root folder."""
    raw, work = Path(args.raw_dir), Path(args.work_dir)
    aug, split_root = work / "augmented", work / "tumorous_and_nontumorous"
    for src, cls, n in (("yes", "tumorous", args.aug_yes), ("no", "nontumorous", args.aug_no)):
        out = aug / src
        print(f"Augmenting {raw / src} -> {out} ({n + 1} copies per image)")
        augment_folder(raw / src, out, n)
        crop_folder_in_place(out)
        copy_split(split_files(list_images(out), seed=args.seed), split_root, cls)
    return split_root


def main() -> None:
    args = parse_args()
    from tensorflow.keras.optimizers import SGD, Adam
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    split_root = Path(args.work_dir) / "tumorous_and_nontumorous" if args.skip_prep else prepare_data(args)

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255, rotation_range=15, width_shift_range=0.1, height_shift_range=0.1,
        shear_range=0.1, zoom_range=0.2, horizontal_flip=True, fill_mode="nearest",
    )
    plain_gen = ImageDataGenerator(rescale=1.0 / 255)
    flow = dict(target_size=IMG_SIZE, batch_size=args.batch_size, class_mode="categorical", color_mode="rgb")
    train = train_gen.flow_from_directory(split_root / "train", shuffle=True, seed=args.seed, **flow)
    valid = plain_gen.flow_from_directory(split_root / "valid", shuffle=False, **flow)
    test = plain_gen.flow_from_directory(split_root / "test", shuffle=False, **flow)
    print("Class indices:", train.class_indices)  # {'nontumorous': 0, 'tumorous': 1}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Phase 1: train the new classification head on a frozen backbone.
    model = build_model()
    model.compile(optimizer=Adam(learning_rate=1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=valid, epochs=args.epochs_head,
              callbacks=callbacks(str(output.with_name("best_model.keras"))))

    # Phase 2: unfreeze the last 40 layers and fine-tune with a small SGD learning rate.
    unfreeze_last(model, 40)
    model.compile(optimizer=SGD(learning_rate=1e-5, momentum=0.9),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=valid, epochs=args.epochs_finetune,
              callbacks=callbacks(str(output.with_name("best_model_finetuned.keras"))))

    model.save(output)
    loss, acc = model.evaluate(test, verbose=1)
    print(f"Saved {output}\nTest loss: {loss:.4f}  Test accuracy: {acc * 100:.2f}%")


if __name__ == "__main__":
    main()
