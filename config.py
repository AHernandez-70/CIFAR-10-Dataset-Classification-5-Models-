# configuration file 
from dataclasses import dataclass, field 
from pathlib import Path

import torch

@dataclass
class Config:
    # dataset 
    dataset_name: str = "uoft-cs/cifar10"
    image_size: int = 32
    num_channels: int = 3
    num_classes: int = 10
    mean: tuple = (0.5, 0.5, 0.5)
    std: tuple = (0.5, 0.5, 0.5)
    classes: tuple = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

    # dataloader 
    batch_size: int = 64
    num_workers: int = 4

    # training 
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    momentum: float = 0.9
    optimizer: str = "adam"
    seed: int = 42

    # device 
    device: str = field(
        default_factory=lambda: (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    )

    # paths 
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("outputs/checkpoints")
    log_dir: Path = Path("outputs/logs")


    # logging and checkpointing 
    log_interval: int = 75
    save_best_only: bool = True 

    def __post_init__(self):
        for d in (self.output_dir, self.checkpoint_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)

config = Config()

if __name__ == "__main__":
    print(config)