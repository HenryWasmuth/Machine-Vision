import csv
import os
from collections import Counter
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA_DIR = Path(os.environ.get("MACHINE_VISION_DATA_DIR", RESULTS.parents[1] / "data"))
FIGURES = RESULTS / "performance_figures"

MODEL_NAMES = {
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet-18",
    "mobilenet_v3": "MobileNetV3",
}
COLORS = ["#167D82", "#4267A9", "#CA762E"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, filename):
    fig.savefig(FIGURES / filename, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_overall(models):
    fig, (accuracy_ax, loss_ax) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    names = [MODEL_NAMES[row["model"]] for row in models]
    for key, label, color, offset in [
        ("validation_accuracy", "Validation", "#94B7CE", -0.18),
        ("test_accuracy", "Test", "#245681", 0.18),
    ]:
        bars = accuracy_ax.barh(
            [i + offset for i in range(len(models))],
            [100 * float(row[key]) for row in models],
            height=0.32, label=label, color=color,
        )
        accuracy_ax.bar_label(bars, fmt="%.1f%%", padding=4)
    accuracy_ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 105), xlabel="Accuracy (%)")
    accuracy_ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)

    bars = loss_ax.barh(range(len(models)), [float(row["test_loss"]) for row in models],
                       height=0.45, color="#245681")
    loss_ax.bar_label(bars, fmt="%.3f", padding=4)
    loss_ax.set(yticks=range(len(names)), yticklabels=[], xlim=(0, 0.9), xlabel="Test loss")
    for ax in (accuracy_ax, loss_ax):
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "model_performance.png")


def load_breed_scores(models):
    names = {}
    expected_labels = []
    annotations = DATA_DIR / "oxford-iiit-pet" / "annotations" / "test.txt"
    for line in annotations.read_text(encoding="utf-8").splitlines():
        image, class_id, *_ = line.split()
        label = int(class_id) - 1
        expected_labels.append(label)
        names[label] = image.rsplit("_", 1)[0].replace("_", " ").title()

    support = Counter(expected_labels)
    recalls = {}
    for row in models:
        model = row["model"]
        filename = f"{model}_{row['initialization']}_predictions.csv"
        path, = RESULTS.glob(f"*/{filename}")
        predictions = read_csv(path)
        actual = [int(item["true_label"]) for item in predictions]
        predicted = [int(item["predicted_label"]) for item in predictions]
        if actual != expected_labels:
            raise ValueError(f"Test labels do not match the dataset order in {path}")

        correct = Counter(a for a, p in zip(actual, predicted) if a == p)
        if not isclose(correct.total() / len(actual), float(row["test_accuracy"])):
            raise ValueError(f"Test accuracy does not match the predictions in {path}")
        recalls[model] = {label: 100 * correct[label] / count for label, count in support.items()}

        errors = Counter((a, p) for a, p in zip(actual, predicted) if a != p)
        print(MODEL_NAMES[model], f"({len(actual)} test images)")
        for (actual_label, predicted_label), count in errors.most_common(3):
            print(f"  {names[actual_label]} -> {names[predicted_label]}: {count}")

    return names, support, recalls


def plot_breed_recall(names, support, recalls):
    hardest = sorted(names, key=lambda label: sum(scores[label] for scores in recalls.values()))[:10]
    fig, ax = plt.subplots(figsize=(8.2, 5.5), layout="constrained")
    for (model, scores), offset, color in zip(recalls.items(), [-0.23, 0, 0.23], COLORS):
        ax.barh([i + offset for i in range(len(hardest))],
                [scores[label] for label in hardest], height=0.21,
                color=color, label=MODEL_NAMES[model])
    ax.set(
        yticks=range(len(hardest)),
        yticklabels=[f"{names[label]} (n={support[label]})" for label in hardest],
        xlim=(0, 100),
        xlabel="Test recall (% of images of that breed classified correctly)",
        title="10 breeds with the lowest mean test recall across models",
    )
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "hardest_breeds.png")
    for label in hardest[:3]:
        print(names[label], [round(scores[label], 1) for scores in recalls.values()])


def main():
    models = sorted(read_csv(RESULTS / "final_model_comparison.csv"),
                    key=lambda row: float(row["test_accuracy"]), reverse=True)
    names, support, recalls = load_breed_scores(models)
    FIGURES.mkdir(exist_ok=True)
    plot_overall(models)
    plot_breed_recall(names, support, recalls)


if __name__ == "__main__":
    main()
