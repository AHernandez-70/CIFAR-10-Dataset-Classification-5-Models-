# CIFAR-10-Dataset-Classification-5-Models-

This project compares logistic regression, k-nearest neighbors (kNN), a feedforward neural network (FFNN), a convolutional neural network (CNN), and a vision transformer (ViT) on [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10). The dataset contains 32 x 32 RGB images in 10 classes.

## Setup

In PowerShell, from the project directory, create a virtual environment if you do not already have `.venv`:

```powershell
python -m venv .venv
```

Install the libraries:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision "datasets[vision]" pandas pyarrow scikit-learn matplotlib
```

The first run downloads the dataset and caches the decoded arrays in `data/cifar10.npz`. A Hugging Face token is not required for this public dataset, although unauthenticated download warnings may appear.

## Running the project

```powershell
# Train and evaluate all models with their fixed settings
.\.venv\Scripts\python.exe main.py

# Train selected models
.\.venv\Scripts\python.exe main.py --models lr cnn

# Test five learning rates for each neural network
.\.venv\Scripts\python.exe main.py --tune
```

Valid model names are `lr`, `knn`, `ffnn`, `cnn`, and `vit`. The tuning option runs logistic regression and kNN once with fixed settings; only the neural-network learning rates are varied. A full CPU sweep can take a long time: it trains each neural network five times for 50 epochs each.

Each run overwrites `results/results.json` and `results/summary.png`. A tuning run also writes a `*_sweep.png` for each selected neural network. PyTorch model weights are saved in `results/` as `ffnn_best.pt`, `cnn_best.pt`, and `vit_best.pt` when those models are run.

## Data and evaluation

`main.py` starts with CIFAR-10's 50,000 training and 10,000 test images. It reserves 20% of the original training set for validation using a stratified split, then takes 10,000 training and 2,000 validation examples. The resulting subsets are not explicitly re-stratified. The test set remains separate. The seed is `1234`.

All models in `main.py` use pixel values scaled to `[0, 1]`. Logistic regression, kNN, FFNN, and CNN use the 10,000-example training subset; ViT uses its first 2,500 examples to reduce runtime. This difference should be considered when comparing models.

For each neural-network candidate, the epoch with the highest validation accuracy is retained. During a sweep, the learning rate with the highest such validation accuracy is selected. Test accuracy is reported after selection. The summary includes training, validation, and test accuracy, the training-minus-validation gap, and a confusion matrix for the model with the highest validation accuracy.

Neural-network training accuracy is measured during the training epoch, while weights are changing and dropout is active where applicable. kNN training accuracy is measured on its stored training examples, which can include each example itself as a neighbor. These training scores are therefore not directly comparable in the same way as validation or test scores.

`data/dataset.py` is a separate DataLoader example; it normalizes images using mean and standard deviation `(0.5, 0.5, 0.5)`. It is not the data pipeline used by `main.py`. Likewise, `config.py` is not currently used by `main.py`; the experiment settings below come from `main.py` and the model files.

## Models and hyperparameters

A **hyperparameter** is a setting chosen before or during training, rather than a weight learned by the model.

### Logistic regression (`lr`)

This linear classifier flattens each image into 3,072 pixel features and learns class scores from them.

- **C = 0.01:** inverse regularization strength. Smaller values impose stronger regularization on the weights.
- **Maximum iterations = 1,000:** limit on optimization steps, not epochs. A convergence warning means the optimizer reached its limit before meeting its stopping criterion.
- **Seed = 1234:** random state passed to the classifier. The solver and other unspecified options use the installed scikit-learn defaults.

### k-nearest neighbors (`knn`)

kNN stores training examples and classifies an image by voting among the most similar stored images after resizing and flattening.

- **k = 7:** number of neighbors used for voting.
- **Image size = 32:** images are resized to 32 x 32 before flattening.
- **n_jobs = -1:** use available parallel workers for neighbor searches. Other neighbor and distance settings use scikit-learn defaults.

### Feedforward neural network (`ffnn`)

The FFNN flattens each image and passes its pixels through two fully connected layers before producing class scores.

- **Input features = 3,072:** 32 x 32 pixels with three channels.
- **Hidden layers = 512 and 256 units:** number of neurons in each layer.
- **Dropout = 0.3:** randomly drops 30% of activations during training to reduce overfitting.
- **Output classes = 10.**
- **Default learning rate = 0.001; weight decay = 0.0001.**
- **Trainable parameters = 1,707,274.**

### Convolutional neural network (`cnn`)

The CNN uses convolutional filters to learn spatial image features, followed by a fully connected classifier.

- **Convolution channels = 32, then 64:** numbers of learned feature maps.
- **Kernel size = 3 x 3; padding = 1:** size and padding of each convolution.
- **Max pooling = 2 x 2:** halves the image height and width after each convolution.
- **Hidden classifier units = 128; output classes = 10.**
- **Default learning rate = 0.001; weight decay = 0.**
- **Trainable parameters = 545,098.**

### Vision transformer (`vit`)

The ViT divides each image into patches and uses self-attention to relate them. A classification token is used to predict the image class.

- **Image size = 32; patch size = 4:** creates 64 non-overlapping 4 x 4 patches.
- **Embedding dimension = 128:** size of each patch representation.
- **Depth = 4:** number of transformer encoder layers.
- **Attention heads = 4:** parallel attention mechanisms in each layer.
- **MLP dimension = 256:** hidden size of the encoder's feedforward block.
- **Dropout = 0.1; output classes = 10.**
- **Training subset = 2,500 images.**
- **Default learning rate = 0.0005; weight decay = 0.05; cosine schedule enabled.**
- **Trainable parameters = 546,186.**

### Shared neural-network training

- **Epochs = 50:** full passes through the model's training subset per candidate.
- **Batch size = 128:** examples used for each optimizer update.
- **Optimizer = AdamW:** updates neural-network weights; weight decay controls regularization.
- **Loss = cross-entropy:** measures how well the predicted class scores match the labels.
- **Learning rate:** controls the update size. With `--tune`, each neural network tests `0.0001`, `0.0003`, `0.0005`, `0.001`, and `0.003`, while its other settings stay fixed.
- **Cosine schedule:** enabled for ViT only; decreases its learning rate over training.
- **Seed = 1234:** initializes PyTorch before each candidate.

## Saved results

The currently saved [results](results/results.json) contain a five-value learning-rate sweep and 50 recorded epochs for each selected neural network. The best learning rate and epoch below were chosen by validation accuracy.

| Model | Training accuracy | Validation accuracy | Test accuracy | Best learning rate | Best epoch |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 46.55% | 38.10% | 39.49% | Not applicable | Not applicable |
| kNN | 42.07% | 30.00% | 29.79% | Not applicable | Not applicable |
| FFNN | 51.49% | 47.00% | 47.05% | 0.0003 | 45 |
| CNN | 82.37% | 60.85% | 61.93% | 0.0005 | 41 |
| ViT | 66.32% | 44.30% | 44.06% | 0.0003 | 41 |

CNN was the best model by validation accuracy in these saved results. The JSON file does not record every setting or the exact command used, so the current settings above should not be treated as proof of all settings in an older run.

The sweep charts contain five points because each point is one learning-rate candidate, not an epoch. `summary.png` contains the selected neural networks' epoch-by-epoch training and validation curves.

To regenerate charts from the saved results without retraining:

```powershell
.\.venv\Scripts\python.exe -c "import json, numpy as np; from pathlib import Path; from evaluation.evaluate import _plot; p = Path('results'); d = json.loads((p / 'results.json').read_text()); _plot(d['models'], np.array(d['confusion_matrix']), d['best_model'], p)"
```

This overwrites chart files and can only plot data already saved in the JSON file.
