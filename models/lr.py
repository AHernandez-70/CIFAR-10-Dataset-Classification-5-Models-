# logistic regression model 

from inspect import signature

import numpy as np 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score 

def flatten(images: np.ndarray) -> np.ndarray:
    return images.reshape(len(images), -1).astype(np.float32) / 255.0

# train the logistic regression 
def train_lr(x_train_img, y_train, x_val_img, y_val, max_iter=1000, seed=1234, c=1.0, verbose=True):
    if verbose:
        print("\n-----Logistic Regression-----")
    if "alpha" in signature(LogisticRegression).parameters:
        model = LogisticRegression(max_iter=max_iter, random_state=seed, alpha=1.0 / c)
    else:
        model = LogisticRegression(max_iter=max_iter, random_state=seed, C=c)
    x_train = flatten(x_train_img)
    model.fit(x_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(x_train))
    val_acc = accuracy_score(y_val, model.predict(flatten(x_val_img)))
    if verbose:
        print("Validation accuracy: ", round(val_acc, 5))
    return {
        "name": "Logistic Regression",
        "model": model,
        "val_acc": val_acc,
        "predict": lambda imgs: model.predict(flatten(imgs)),
        "details": {"train_acc": train_acc},
    }