# k nearest neighbor model 

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

# resize and flatten 
def resize_and_flatten(images: np.ndarray, size: int = 32) -> np.ndarray:
    out = [
        np.array(Image.fromarray(img).resize((size, size)),
                 dtype=np.float32).flatten() / 255.0
                 for img in images
    ]
    return np.array(out)


# train kNN
def train_knn(x_train_img, y_train, x_val_img, y_val,
              k_values=(3, 5, 7), train_size=None, image_size=32, verbose=True):
    if verbose:
        print("\n-----kNN-----")
    X_train = resize_and_flatten(x_train_img[:train_size], image_size)
    y_train = y_train[:train_size]
    X_val = resize_and_flatten(x_val_img, image_size)

    scores, best_model, best_k, best_acc = {}, None, None, -1.0
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        scores[k] = acc
        if verbose:
            print(f"k={k}: validation accuracy {acc:.5f}")
        if acc > best_acc:
            best_model, best_k, best_acc = model, k, acc

    if verbose:
        print("Best k:", best_k)
    train_acc = accuracy_score(y_train, best_model.predict(X_train))
    return {
        "name": "kNN",
        "model": best_model,
        "val_acc": best_acc,
        "predict": lambda imgs: best_model.predict(resize_and_flatten(imgs, image_size)),
        "details": {"best_k": best_k, "all_k": scores, "train_acc": train_acc},
    }