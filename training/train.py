"""Generic training loop for any PyTorch model (FFNN, CNN, ViT).

Returns the same dict format as lr.py / knn.py so evaluate.py can treat all models alike.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, 32, 32, 3) uint8 -> (N, 3, 32, 32) float32 in [0, 1]."""
    return torch.tensor(images.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0


@torch.no_grad()
def get_logits(model: nn.Module, x: torch.Tensor, device, batch_size=1000) -> torch.Tensor:
    """Batched inference so big sets (the 10k test set) don't need to fit on the GPU at once."""
    model.eval()
    return torch.cat([model(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)])


def train_torch_model(name, model_fn, x_train_img, y_train, x_val_img, y_val,
                      epochs=10, batch_size=128, lr=1e-3, weight_decay=0.0,
                      cosine=False, seed=1234, verbose=True):
    if verbose:
        print(f"\n--- {name} ---")
    torch.manual_seed(seed)  # seed before building the model so initial weights are reproducible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print("Using device:", device)

    X_train, X_val = to_tensor(x_train_img), to_tensor(x_val_img)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    loader = DataLoader(TensorDataset(X_train, y_train_t), batch_size=batch_size, shuffle=True)

    model = model_fn().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine else None

    best_acc, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        # ---- one pass over the training data ----
        model.train()
        total_loss, correct = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = F.cross_entropy(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (out.argmax(1) == labels).sum().item()
        if scheduler:
            scheduler.step()

        # ---- validation (train acc above is measured *during* training, with dropout on) ----
        val_logits = get_logits(model, X_val, device)
        val_loss = F.cross_entropy(val_logits, y_val_t).item()
        val_acc = (val_logits.argmax(1) == y_val_t).float().mean().item()
        row = {"epoch": epoch, "train_loss": total_loss / len(X_train), "train_acc": correct / len(X_train),
               "val_loss": val_loss, "val_acc": val_acc}
        history.append(row)
        if verbose:
            print(f"Epoch {epoch:2d} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} "
                  f"| val loss {val_loss:.4f} acc {val_acc:.4f}")
        else:
            print(f"Epoch {epoch}: training accuracy {row['train_acc']:.4f} | validation accuracy {val_acc:.4f}")

        # keep the weights from the best epoch (by validation accuracy)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    if verbose:
        print(f"Best validation accuracy {best_acc:.4f} (epoch {best_epoch})")

    return {
        "name": name,
        "model": model,
        "val_acc": best_acc,
        "predict": lambda imgs: get_logits(model, to_tensor(imgs), device).argmax(1).numpy(),
        "details": {
            "params": n_params,
            "best_epoch": best_epoch,
            "train_acc": history[best_epoch - 1]["train_acc"],  # for the overfitting gap
            "history": history,
        },
    }