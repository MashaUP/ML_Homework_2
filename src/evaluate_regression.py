"""Score the saved localisation network on the test split, next to a trivial guess.

The network receives the whole frame and the class to look for, and answers with the
centre of the object. The trivial guess ignores the image: it always answers with the
median position that the class has in the training split.

Usage (from the repository root):
    python src/evaluate_regression.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "processed" / "best_regression_model.h5"
IMAGES = ROOT / "data" / "spqr_dataset" / "images"
SIZE = 128


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Train and test rows, with the same 60/20/20 split by image as the notebook."""
    data = pd.read_csv(ROOT / "processed" / "cleaned_dataset.csv")
    data["cx"] = (data["xmin"] + data["xmax"]) / 2 / data["width"]
    data["cy"] = (data["ymin"] + data["ymax"]) / 2 / data["height"]
    train, rest = train_test_split(data["filename"].unique(), train_size=0.6, random_state=42)
    _, test = train_test_split(rest, train_size=0.5, random_state=42)
    pick = lambda names: data[data["filename"].isin(names)].reset_index(drop=True)
    return pick(train), pick(test), sorted(data["class"].unique())


def load_model(path: Path) -> tf.keras.Model:
    """Rebuild the two-branch network of the notebook and copy the saved weights (see evaluate.py)."""
    layers = tf.keras.layers
    with h5py.File(path) as f:
        saved = json.loads(f.attrs["model_config"])["config"]["layers"]
        weights: dict[str, np.ndarray] = {}
        f["model_weights"].visititems(
            lambda name, node: weights.__setitem__(name, node[()]) if isinstance(node, h5py.Dataset) else None
        )

    def weights_of(name: str) -> list[np.ndarray]:
        found = {k.split("/")[-1].split(":")[0]: v for k, v in weights.items() if k.startswith(f"{name}/")}
        order = ("gamma", "beta", "moving_mean", "moving_variance") if "gamma" in found else ("kernel", "bias")
        return [found[key] for key in order]

    names = {kind: [l["config"]["name"] for l in saved if l["class_name"] == kind] for kind in ("Conv2D", "BatchNormalization", "Dense")}
    units = [l["config"]["units"] for l in saved if l["class_name"] == "Dense"]
    conv = [layers.Conv2D(n, 3, padding="same", activation="relu") for n in (32, 64, 128)]
    norm = [layers.BatchNormalization() for _ in range(2)]
    dense = [layers.Dense(n, activation="relu") for n in units[:-1]] + [layers.Dense(units[-1], activation="sigmoid")]

    frame, wanted = tf.keras.Input((SIZE, SIZE, 3)), tf.keras.Input((5,))
    x = norm[0](layers.MaxPooling2D()(conv[0](frame)))
    x = norm[1](layers.MaxPooling2D()(conv[1](x)))
    x = layers.MaxPooling2D()(conv[2](x))
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Concatenate()([x, dense[0](wanted)])
    for layer in dense[1:]:                      # dropout does nothing at inference time
        x = layer(x)
    model = tf.keras.Model([frame, wanted], x)

    for layer, name in zip(conv + norm, names["Conv2D"] + names["BatchNormalization"]):
        layer.set_weights(weights_of(name))
    by_shape = {weights_of(name)[0].shape: name for name in names["Dense"]}
    for layer in dense:
        layer.set_weights(weights_of(by_shape[tuple(layer.get_weights()[0].shape)]))
    return model


def main() -> None:
    train, test, classes = load_split()
    frames = np.stack([
        np.asarray(Image.open(IMAGES / name).convert("RGB").resize((SIZE, SIZE), Image.NEAREST), np.float32) / 255
        for name in test["filename"]
    ])
    wanted = np.eye(len(classes), dtype="float32")[test["class"].map({c: i for i, c in enumerate(classes)})]
    truth = test[["cx", "cy"]].to_numpy()
    answer = load_model(MODEL).predict([frames, wanted], batch_size=64, verbose=0)
    trivial = train.groupby("class")[["cx", "cy"]].median().loc[test["class"]].to_numpy()

    scale = test[["width", "height"]].to_numpy()
    print(f"{len(test)} test objects, positions between 0 and 1")
    print(f"{'':22}{'MAE':>8}{'median error':>16}")
    for name, guess in (("network", answer), ("median of the class", trivial)):
        pixels = np.median(np.linalg.norm((guess - truth) * scale, axis=1))
        print(f"{name:22}{np.abs(guess - truth).mean():>8.4f}{pixels:>13.0f} px")
    for i, name in enumerate(classes):
        rows = (test["class"] == name).to_numpy()
        print(f"  {name:20}{np.abs(answer[rows] - truth[rows]).mean():>8.4f}")


if __name__ == "__main__":
    main()
