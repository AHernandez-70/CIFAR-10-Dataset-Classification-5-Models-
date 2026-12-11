"""Test-set evaluation, overfitting gaps, confusion matrix and plots for all models."""
import json
from pathlib import Path

import numpy as np

class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def confusion_matrix(y_true, y_pred, n=10):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)  # rows = true class, cols = predicted class
    return cm


def evaluate_models(results, x_test_img, y_test, out_dir="results"):
    """Run each model on the test set ONCE, print a comparison table, save json + plots."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    summary, preds = {}, {}
    for r in results:
        preds[r["name"]] = r["predict"](x_test_img)
        test_acc = float((preds[r["name"]] == y_test).mean())
        d = r["details"]
        train_acc = d.get("train_acc")
        summary[r["name"]] = {
            "train_acc": train_acc,
            "val_acc": r["val_acc"],
            "test_acc": test_acc,
            # overfitting signal: how much better the model does on data it trained on
            "train_val_gap": None if train_acc is None else train_acc - r["val_acc"],
            **{k: v for k, v in d.items() if k != "train_acc"},
        }

    # ---- comparison table ----
    print("\n=== Results ===")
    print(f"{'Model':22s} {'Train':>7s} {'Val':>7s} {'Test':>7s} {'Gap(tr-val)':>12s}")
    for name, s in summary.items():
        tr = "   -   " if s["train_acc"] is None else f"{s['train_acc']:7.4f}"
        gap = "     -" if s["train_val_gap"] is None else f"{s['train_val_gap']:+12.4f}"
        print(f"{name:22s} {tr} {s['val_acc']:7.4f} {s['test_acc']:7.4f} {gap:>12s}")

    # ---- confusion matrix for the best model ----
    best = max(summary, key=lambda n: summary[n]["val_acc"])
    cm = confusion_matrix(y_test, preds[best])
    per_class = cm.diagonal() / cm.sum(axis=1)
    print(f"\nPer-class test accuracy for the best model ({best}):")
    for c, a in zip(class_names, per_class):
        print(f"  {c:11s} {a:.3f}")

    (out_dir / "results.json").write_text(json.dumps(
        {"models": summary, "best_model": best, "confusion_matrix": cm.tolist()}, indent=2, default=float))
    print("\nSaved", out_dir / "results.json")
    _plot(summary, cm, best, out_dir)
    return summary


def _plot(summary, cm, best, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))

    # validation vs test accuracy per model
    names = list(summary)
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, [summary[n]["val_acc"] for n in names], 0.4, label="validation")
    ax[0].bar(x + 0.2, [summary[n]["test_acc"] for n in names], 0.4, label="test")
    ax[0].set_xticks(x, names, rotation=20)
    ax[0].set_ylabel("accuracy"); ax[0].set_title("Validation vs test"); ax[0].legend()

    # train vs val accuracy per epoch: a widening gap = overfitting
    for n in names:
        h = summary[n].get("history")
        if h:
            ep = [e["epoch"] for e in h]
            line, = ax[1].plot(ep, [e["val_acc"] for e in h], label=f"{n} val")
            ax[1].plot(ep, [e["train_acc"] for e in h], "--", color=line.get_color(), label=f"{n} train")
    ax[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax[1].set_xlabel("epoch"); ax[1].set_title("Train (dashed) vs validation accuracy"); ax[1].legend(fontsize=7)

    # confusion matrix of the best model
    ax[2].imshow(cm, cmap="Blues")
    ax[2].set_xticks(range(10), class_names, rotation=90, fontsize=7)
    ax[2].set_yticks(range(10), class_names, fontsize=7)
    ax[2].set_xlabel("predicted"); ax[2].set_ylabel("true"); ax[2].set_title(f"Confusion matrix: {best}")

    fig.tight_layout()
    fig.savefig(out_dir / "summary.png", dpi=130)
    plt.close(fig)
    print("Saved", out_dir / "summary.png")

    for name in names:
        sweep = summary[name].get("sweep")
        if not sweep:
            continue
        fig, ax = plt.subplots()
        ax.plot(sweep["values"], sweep["val_acc"], marker="o")
        if sweep["parameter"] != "k":
            ax.set_xscale("log")
        ax.set_xlabel(sweep["parameter"])
        ax.set_ylabel("validation accuracy")
        ax.set_title(f"{name}: hyperparameter sweep")
        fig.tight_layout()
        path = out_dir / f"{name.lower().replace(' ', '_')}_sweep.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print("Saved", path)