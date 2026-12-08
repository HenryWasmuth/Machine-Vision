import os
import torch
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from pathlib import Path
import random


# Dataset directory
DATA_DIR = Path(
    os.environ.get(
        "MACHINE_VISION_DATA_DIR",
        Path(__file__).resolve().parents[2] / "data"
    )
)

BATCH_SIZE = 32
NUM_CLASSES = 37
SEED = 42


# --------------------------------------------------
# Cutout augmentation
# --------------------------------------------------

class Cutout:
    def __init__(self, size=50, p=0.5):
        self.size = size
        self.p = p

    def __call__(self, image):

        if random.random() > self.p:
            return image

        _, height, width = image.shape

        y = random.randint(0, height - 1)
        x = random.randint(0, width - 1)

        half_size = self.size // 2

        y1 = max(0, y - half_size)
        y2 = min(height, y + half_size)

        x1 = max(0, x - half_size)
        x2 = min(width, x + half_size)

        image = image.clone()
        image[:, y1:y2, x1:x2] = 0

        return image


# --------------------------------------------------
# Shared transformations
# --------------------------------------------------

color_jitter = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.2,
    hue=0.05
)

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


# --------------------------------------------------
# Training transformations
# --------------------------------------------------

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        224,
        scale=(0.8, 1.0)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    color_jitter,

    transforms.ToTensor(),

    Cutout(size=50, p=0.5),

    normalize
])


# --------------------------------------------------
# Validation transformations
# --------------------------------------------------

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])


# --------------------------------------------------
# Test transformations
# --------------------------------------------------

test_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    normalize
])


# --------------------------------------------------
# Load datasets and create DataLoaders
# --------------------------------------------------


def get_dataloaders(batch_size=BATCH_SIZE):

    train_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=train_transform,
        download=False
    )

    val_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=val_transform,
        download=False
    )

    test_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="test",
        target_types="category",
        transform=test_transform,
        download=False
    )

    # Reproducible 80/20 split
    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    ).tolist()

    train_size = int(0.8 * len(indices))

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    # DataLoader settings
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": 2,
        "pin_memory": False
    }

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        **loader_kwargs
    )

    val_loader = DataLoader(
        val_subset,
        shuffle=False,
        **loader_kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs
    )

    return train_loader, val_loader, test_loader

