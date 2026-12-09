import random
from copy import copy
from pathlib import Path

import matplotlib
import torch
from torchvision.datasets import OxfordIIITPet

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import DATA_DIR, SEED, get_dataloaders, test_transform, train_transform, val_transform


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "augmentation_figures"
EXAMPLE_COUNT = 3


def display_image(image):
    normalize = test_transform.transforms[-1]
    mean = image.new_tensor(normalize.mean)[:, None, None]
    std = image.new_tensor(normalize.std)[:, None, None]
    return (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def always_apply(transform):
    example_transform = copy(transform)
    example_transform.p = 1.0
    return example_transform


def save_comparison(filename, headings, rows):
    fig, axes = plt.subplots(
        len(rows), len(headings), figsize=(2.2 * len(headings), 2.25 * len(rows)),
        layout="constrained", squeeze=False
    )
    for ax, heading in zip(axes[0], headings):
        ax.set_title(heading, fontsize=11)
    for axis_row, images in zip(axes, rows):
        for ax, image in zip(axis_row, images):
            ax.imshow(image)
            ax.set_axis_off()

    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    dataset = OxfordIIITPet(
        root=str(DATA_DIR), split="trainval", target_types="category", download=False
    )
    train_loader, val_loader, _ = get_dataloaders()
    train_indices = random.sample(train_loader.dataset.indices, EXAMPLE_COUNT)
    val_indices = random.sample(val_loader.dataset.indices, EXAMPLE_COUNT)

    crop, flip, rotation, jitter, to_tensor, cutout, _ = train_transform.transforms
    resize = test_transform.transforms[0]
    flip_example = always_apply(flip)
    cutout_example = always_apply(cutout)
    method_rows = []
    pipeline_rows = []
    for train_index, val_index in zip(train_indices, val_indices):
        train_image, _ = dataset[train_index]
        val_image, _ = dataset[val_index]
        baseline = resize(train_image)

        method_rows.append([
            baseline,
            crop(train_image),
            flip_example(baseline),
            rotation(baseline),
            jitter(baseline),
            cutout_example(to_tensor(baseline)).permute(1, 2, 0).numpy(),
        ])
        pipeline_rows.append([
            train_image,
            display_image(train_transform(train_image)),
            val_image,
            display_image(val_transform(val_image)),
        ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_comparison(
        ["Original (resized)", "Random resized crop", "Horizontal flip",
         f"Rotation (±{rotation.degrees[1]:g}°)", "Color jitter",
         f"Cutout ({cutout.size} px)"],
        method_rows,
    )
    save_comparison(
        ["Training original", "Training pipeline", "Validation original", "Validation pipeline"],
        pipeline_rows,
    )


if __name__ == "__main__":
    main()
