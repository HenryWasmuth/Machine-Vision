
import random
import matplotlib.pyplot as plt

from torchvision.datasets import OxfordIIITPet
from torchvision import transforms

from dataset import DATA_DIR, get_dataloaders


def denormalize(image):
    """Reverse ImageNet normalization for visualization."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    image = image.clone()

    for channel in range(3):
        image[channel] = image[channel] * std[channel] + mean[channel]

    image = image.clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def show_comparison(original_dataset, subset, title):
    """Compare original images with images from the actual dataset."""
    augmented_dataset = subset.dataset
    selected_indices = random.sample(subset.indices, 4)

    fig, axes = plt.subplots(4, 2, figsize=(10, 13))
    fig.suptitle(title, fontsize=16, y=0.98)

    for row, idx in enumerate(selected_indices):
        # Original image
        original_image, original_label = original_dataset[idx]

        # Apply the actual transformations from dataset.py once
        augmented_image, augmented_label = augmented_dataset[idx]

        axes[row, 0].imshow(original_image)
        axes[row, 1].imshow(denormalize(augmented_image))

        axes[row, 0].set_ylabel(f"Image {row + 1}", rotation=0, labelpad=35)

        axes[row, 0].axis("off")
        axes[row, 1].axis("off")

    axes[0, 0].set_title("Original image", fontsize=12)
    axes[0, 1].set_title("After augmentation", fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def show_crop_comparison(original_dataset, indices):
    """Compare normal Resize with RandomResizedCrop."""
    resize_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    crop_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            224,
            scale=(0.8, 1.0)
        ),
        transforms.ToTensor()
    ])

    fig, axes = plt.subplots(4, 3, figsize=(12, 13))
    fig.suptitle(
        "Comparison: Resize vs. RandomResizedCrop",
        fontsize=16,
        y=0.98
    )

    for row, idx in enumerate(indices):
        # Get original PIL image without transformations
        original_pil, label = original_dataset[idx]

        # Apply transformations separately
        resized_image = resize_transform(original_pil)
        cropped_image = crop_transform(original_pil)

        axes[row, 0].imshow(original_pil)
        axes[row, 1].imshow(resized_image.permute(1, 2, 0))
        axes[row, 2].imshow(cropped_image.permute(1, 2, 0))

        axes[row, 0].set_ylabel(f"Label: {label}", rotation=0, labelpad=40)

        for ax in axes[row]:
            ax.axis("off")

    axes[0, 0].set_title("Original", fontsize=12)
    axes[0, 1].set_title("Normal Resize", fontsize=12)
    axes[0, 2].set_title("RandomResizedCrop", fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def main():
    # Load actual datasets and transformations from dataset.py
    train_loader, val_loader, test_loader = get_dataloaders()

    # Load original images without augmentation
    original_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=None,
        download=True
    )

    # Training comparison
    show_comparison(
        original_dataset,
        train_loader.dataset,
        "Training: original vs. augmented images"
    )

    # Validation comparison
    show_comparison(
        original_dataset,
        val_loader.dataset,
        "Validation: original vs. augmented images"
    )

    # Compare Resize and RandomResizedCrop separately
    crop_indices = random.sample(train_loader.dataset.indices, 4)

    show_crop_comparison(
        original_dataset,
        crop_indices
    )


if __name__ == "__main__":
    main()
