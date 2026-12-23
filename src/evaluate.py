"""Score a saved crop classifier on the held-out test split and draw its confusion matrix.

The split is the one used in ``main.ipynb`` (60/20/20 by *image*, seed 42), so crops of
the same frame never end up on both sides.

The models in ``processed/`` were saved by TensorFlow 2.10. Newer versions (Keras 3)
refuse to open them, so the network is rebuilt from the configuration stored in the file
and the weights are copied layer by layer: the script runs with old and new TensorFlow.

Usage (from the repository root):
    pip install -r requirements.txt
    python src/evaluate.py
    python src/evaluate.py --model processed/final_model_128.h5
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "spqr_dataset" / "images"
CANDIDATES = ["best_model_128.keras", "best_mode128.keras"]


def test_rows() -> pd.DataFrame:
    """Test annotations, with the same split as the notebook."""
    data = pd.read_csv(ROOT / "processed" / "cleaned_dataset.csv")
    files = data["filename"].unique()
    _, rest = train_test_split(files, train_size=0.6, random_state=42)
    _, test = train_test_split(rest, train_size=0.2 / (1 - 0.6), random_state=42)
    return data[data["filename"].isin(test)].reset_index(drop=True)


def load_model(path: Path) -> tf.keras.Model:
    layers = tf.keras.layers
    with h5py.File(path) as f:
        config = json.loads(f.attrs["model_config"])["config"]["layers"]
        weights: dict[str, np.ndarray] = {}
        f["model_weights"].visititems(
            lambda name, node: weights.__setitem__(name, node[()]) if isinstance(node, h5py.Dataset) else None
        )
    model = tf.keras.Sequential()
    trainable = []
    for item in config:
        kind, c = item["class_name"], item["config"]
        if kind == "InputLayer":
            model.add(tf.keras.Input(c["batch_input_shape"][1:]))
        elif kind == "Conv2D":
            model.add(layers.Conv2D(c["filters"], c["kernel_size"], strides=c["strides"], padding=c["padding"],
                                    activation=c["activation"], name=c["name"]))
            trainable.append(c["name"])
        elif kind == "MaxPooling2D":
            model.add(layers.MaxPooling2D(c["pool_size"], c["strides"], c["padding"]))
        elif kind == "Flatten":
            model.add(layers.Flatten())
        elif kind == "Dropout":
            model.add(layers.Dropout(c["rate"]))
        elif kind == "Dense":
            model.add(layers.Dense(c["units"], activation=c["activation"], name=c["name"]))
            trainable.append(c["name"])
        else:
            raise ValueError(f"layer not supported: {kind}")
    for name in trainable:
        pick = lambda kind: next(v for k, v in weights.items() if k.startswith(f"{name}/") and kind in k)
        model.get_layer(name).set_weights([pick("kernel"), pick("bias")])
    return model


def crops(rows: pd.DataFrame, size: int) -> np.ndarray:
    batch = np.zeros((len(rows), size, size, 3), np.float32)
    for i, row in enumerate(rows.itertuples()):
        with Image.open(IMAGES / row.filename) as image:
            crop = image.convert("RGB").crop((row.xmin, row.ymin, row.xmax, row.ymax)).resize((size, size))
        batch[i] = np.asarray(crop, np.float32) / 255
    return batch


def draw(matrix: np.ndarray, names: list[str], title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    share = matrix / matrix.sum(1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("blues", ["#f5f9fe", "#9dc8f7", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.2, 6), dpi=160)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if matrix[i, j]:
                ax.text(j, i, f"{matrix[i, j]}", ha="center", va="center", fontsize=13,
                        color="white" if share[i, j] > 0.45 else "#191919", fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), [f"{n}\n{share[i, i]:.0%} recall" for i, n in enumerate(names)])
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, labelsize=11)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Predicted", fontsize=11, color="#666666", labelpad=8)
    ax.set_ylabel("True class", fontsize=11, color="#666666", labelpad=8)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: the best 128x128 classifier in processed/")
    parser.add_argument("--plot", type=Path, default=ROOT / "docs" / "confusion-matrix.png")
    args = parser.parse_args()
    path = args.model or next((ROOT / "processed" / n for n in CANDIDATES if (ROOT / "processed" / n).exists()), None)
    if path is None or not path.exists():
        raise SystemExit("Model not found: pass one with --model")

    rows = test_rows()
    names = sorted(rows["class"].unique())
    truth = rows["class"].map({n: i for i, n in enumerate(names)}).to_numpy()
    model = load_model(path)
    size = model.input_shape[1]
    guess = model.predict(crops(rows, size), batch_size=64, verbose=0).argmax(1)

    matrix = confusion_matrix(truth, guess, labels=range(len(names)))
    recall = matrix.diagonal() / matrix.sum(1)
    majority = np.bincount(truth).max() / len(truth)
    print(f"{path.name}: input {size}x{size}, {model.count_params():,} parameters, {len(rows)} test crops")
    print(f"accuracy {np.mean(guess == truth):.2%} (always '{names[np.bincount(truth).argmax()]}': {majority:.2%}), "
          f"mean recall per class {recall.mean():.2%}")
    print(pd.DataFrame(matrix, index=names, columns=names).to_string())
    draw(matrix, names, f"Test accuracy {np.mean(guess == truth):.1%} on {len(rows):,} crops", args.plot)
    print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
