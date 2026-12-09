import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TASK_DIR = Path(__file__).resolve().parents[1]
RESULTS = TASK_DIR / "results"
MODELS = {
    "resnet18": ("ResNet-18", "#4267A9", "o"),
    "mobilenet_v3": ("MobileNetV3", "#A75818", "s"),
    "efficientnet_b0": ("EfficientNet-B0", "#167D82", "D"),
}


def load_pretrained_results(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {
            row["model"]: row
            for row in csv.DictReader(stream)
            if row["initialization"] == "pretrained"
        }


def main():
    baseline = TASK_DIR.parent / "oppgave 1b)" / "baseline_results.csv"
    run_files = sorted(RESULTS.glob("run*/results_1c.csv"))
    labels = ["1b baseline", *(f"1c Run {path.parent.name[3:]}" for path in run_files)]
    results = [load_pretrained_results(path) for path in [baseline, *run_files]]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for ax, metric, label, scale in zip(
        axes,
        ["test_accuracy", "test_loss"],
        ["Test accuracy (%)", "Test loss"],
        [100, 1],
    ):
        for model, (name, color, marker) in MODELS.items():
            values = [scale * float(run[model][metric]) for run in results]
            ax.plot(range(1, len(labels)), values[1:], color=color, marker=marker, label=name)
            ax.plot(0, values[0], color=color, marker=marker, markerfacecolor="white",
                    markeredgewidth=1.5, linestyle="none")
        ax.axvline(0.5, color="#9CA3AF", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, frameon=False)
    fig.suptitle("Test performance by experiment", fontweight="bold")

    output = RESULTS / "augmentation_figures" / "augmentation_run_performance.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
