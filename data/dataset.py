# this is for inputting the CIFAR 10 dataset 

import torchvision 
import torchvision.transforms as transforms
from datasets import load_dataset
from torch.utils.data import DataLoader

# load the data 
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),

])

def apply_transform(batch):
    # cifar 10 columns are img and "label"
    batch["img"] = [transform(img.convert("RGB")) for img in batch["img"]]
    return batch 

# datasets 
def get_cifar10_dataset():
    ds = load_dataset("uoft-cs/cifar10")
    ds = ds.with_transform(apply_transform)
    return ds["train"], ds["test"]

def collate_fn(batch):
    import torch 
    images = torch.stack([item["img"] for item in batch])
    labels = torch.tensor([item["label"] for item in batch])
    return images, labels

# dataloaders
def get_dataloaders(batch_size=64, num_workers=2):
    train_set, test_set = get_cifar10_dataset()
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, test_loader

# class names in label order 
classes = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(images.shape, labels.shape)