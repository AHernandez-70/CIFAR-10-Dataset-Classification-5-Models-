"""Entry point: load CIFAR-10, train the chosen models, evaluate them.

Usage:
    python main.py                          # all models
    python main.py --models lr knn ffnn     # only some of them
"""
import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from evaluation.evaluate import evaluate_models

seed = 1234
val_fraction = 0.20      # held out from the 50k training images before subsampling
train_size = 10_000
val_size = 2_000

hf_base = "hf://datasets/uoft-cs/cifar10/"
hf_splits = {
    "train": "plain_text/train-00000-of-00001.parquet",
    "test": "plain_text/test-00000-of-00001.parquet",
}
cache_file = Path("data/cifar10.npz")
results_dir = "results"

# Hyperparameters for the PyTorch models (passed to train.train_torch_model)
torch_settings = {
    "ffnn": dict(epochs=50, lr=1e-3, weight_decay=1e-4),
    "cnn":  dict(epochs=50, lr=1e-3, weight_decay=0.0),
    "vit":  dict(epochs=50, lr=5e-4, weight_decay=0.05, cosine=True),
}
all_models = ["lr", "knn", "ffnn", "cnn", "vit"]
vit_train_size = 2_500
sweep_values = {
    "ffnn": (1e-4, 3e-4, 5e-4, 1e-3, 3e-3),
    "cnn": (1e-4, 3e-4, 5e-4, 1e-3, 3e-3),
    "vit": (1e-4, 3e-4, 5e-4, 1e-3, 3e-3),
}
# ------------------------------------------


def decode_images(column) -> np.ndarray:
    return np.array([
        np.array(Image.open(BytesIO(item["bytes"])).convert("RGB"), dtype=np.uint8)
        for item in column
    ])


def load_raw():
    """CIFAR-10 as uint8 arrays; downloaded once, then cached locally."""
    if cache_file.exists():
        print("Loading cached CIFAR-10 from", cache_file)
        d = np.load(cache_file)
        return d["X_all"], d["y_all"], d["X_test"], d["y_test"]

    print("Downloading CIFAR-10 from Hugging Face (first run only)...")
    df_train = pd.read_parquet(hf_base + hf_splits["train"])
    df_test = pd.read_parquet(hf_base + hf_splits["test"])
    X_all, X_test = decode_images(df_train["img"]), decode_images(df_test["img"])
    y_all, y_test = df_train["label"].to_numpy(), df_test["label"].to_numpy()

    cache_file.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache_file, X_all=X_all, y_all=y_all, X_test=X_test, y_test=y_test)
    return X_all, y_all, X_test, y_test


def load_data():
    """Stratified train/val split, then subsample for speed."""
    X_all, y_all, X_test, y_test = load_raw()
    idx = np.arange(len(y_all))
    train_idx, val_idx = train_test_split(
        idx, test_size=val_fraction, random_state=seed, stratify=y_all
    )
    train_idx, val_idx = train_idx[:train_size], val_idx[:val_size]
    print("Train:", len(train_idx), "| Val:", len(val_idx), "| Test:", len(y_test))
    return X_all[train_idx], y_all[train_idx], X_all[val_idx], y_all[val_idx], X_test, y_test


def run_model(name, x_train, y_train, x_val, y_val, value=None):
    """Train one model by name. Imports are local so unused models (and torch) aren't required."""
    if name == "lr":
        from models.lr import train_lr
        return train_lr(x_train, y_train, x_val, y_val, seed=seed, c=0.01)
    if name == "knn":
        from models.knn import train_knn
        return train_knn(x_train, y_train, x_val, y_val, k_values=(7,))

    from training.train import train_torch_model
    if name == "ffnn":
        from models.fnn import FFNN
        model_fn, display = FFNN, "FFNN"
    elif name == "cnn":
        from models.cnn import SimpleCNN
        model_fn, display = SimpleCNN, "CNN"
    elif name == "vit":
        from models.vit import ViT
        model_fn, display = ViT, "ViT"
        x_train, y_train = x_train[:vit_train_size], y_train[:vit_train_size]
        if value is None:
            print("ViT training images:", len(y_train))
    settings = torch_settings[name].copy()
    if value is not None:
        settings["lr"] = value
    return train_torch_model(display, model_fn, x_train, y_train, x_val, y_val,
                             seed=seed, verbose=value is None, **settings)


def sweep_model(name, x_train, y_train, x_val, y_val):
    parameter = "learning_rate"
    scores, best = [], None
    for value in sweep_values[name]:
        print(f"\n{name}: testing {parameter}={value}")
        result = run_model(name, x_train, y_train, x_val, y_val, value=value)
        scores.append(float(result["val_acc"]))
        print(f"Best validation accuracy: {result['val_acc']:.5f}")
        if best is None or result["val_acc"] > best["val_acc"]:
            best = result
            best_value = value
    print(f"\n{name}: best {parameter}={best_value}, validation accuracy={best['val_acc']:.5f}")
    best["details"]["sweep"] = {
        "parameter": parameter,
        "values": list(sweep_values[name]),
        "val_acc": scores,
        "best_value": best_value,
    }
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=all_models, choices=all_models)
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()

    np.random.seed(seed)
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    # hyperparameters / best epochs are chosen on validation data only...
    results = [
        (sweep_model if args.tune and m in sweep_values else run_model)(
            m, X_train, y_train, X_val, y_val
        )
        for m in args.models
    ]

    evaluate_models(results, X_test, y_test, out_dir=results_dir)

    for r in results:  # save weights of the PyTorch models
        if hasattr(r["model"], "state_dict"):
            import torch
            Path(results_dir).mkdir(exist_ok=True)
            torch.save(r["model"].state_dict(), Path(results_dir) / f"{r['name'].lower()}_best.pt")


if __name__ == "__main__":
    main()