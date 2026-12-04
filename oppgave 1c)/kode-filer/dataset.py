import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from pathlib import Path


# Settings
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BATCH_SIZE = 32
NUM_CLASSES = 37
SEED = 42


# Custom Cutout augmentation

class Cutout:
    def __init__(self, size=50, p=0.5):
        self.size = size
        self.p = p
        self.last_applied = False
        self.last_box = None

    def __call__(self, image):
        self.last_applied = False
        self.last_box = None

        if torch.rand(1).item() > self.p:
            return image

        image = image.clone()
        _, height, width = image.shape

        top = torch.randint(0, height - self.size + 1, (1,)).item()
        left = torch.randint(0, width - self.size + 1, (1,)).item()

        image[:, top:top + self.size, left:left + self.size] = 0

        self.last_applied = True
        self.last_box = (top, left, self.size)

        return image



def get_dataloaders():

    # Normalization using ImageNet statistics
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    # Training augmentations
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            224, scale=(0.8, 1.0)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        Cutout(size=50, p=0.5),
        normalize
    ])

    # Validation augmentations
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        Cutout(size=50, p=0.5),
        normalize
    ])

    # Test preprocessing (no augmentation)
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])

    # Separate training and validation datasets
    train_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=train_transform,
        download=True
    )

    val_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=val_transform,
        download=True
    )

    # Test dataset
    test_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="test",
        target_types="category",
        transform=test_transform,
        download=True
    )

    # Create reproducible 80/20 split
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size

    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    ).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    # Create DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
