from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the confusion matrix stored in a metrics JSON file.",
    )
    parser.add_argument(
        "--json",
        required=True,
        help="Path to a metrics JSON file containing a top-level 'confusion_matrix'.",
    )
    return parser.parse_args()


def load_confusion_matrix(json_path: Path) -> list[list[float]]:
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if "confusion_matrix" not in payload:
        raise KeyError(f"Missing 'confusion_matrix' in JSON file: {json_path}")

    matrix = payload["confusion_matrix"]
    if not isinstance(matrix, list) or not matrix:
        raise ValueError("'confusion_matrix' must be a non-empty 2D list.")

    size = len(matrix)
    for row_index, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != size:
            raise ValueError("'confusion_matrix' must be a square matrix.")
        for column_index, value in enumerate(row):
            if not isinstance(value, (int, float)):
                raise ValueError(
                    f"'confusion_matrix[{row_index}][{column_index}]' must be numeric, got {type(value).__name__}.",
                )

    return matrix


def render_confusion_matrix(matrix: list[list[float]], json_path: Path) -> Path:
    num_classes = len(matrix)
    labels = [str(index) for index in range(num_classes)]
    output_path = json_path.with_name(f"{json_path.stem}_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix - {json_path.stem}")

    max_value = max(max(row) for row in matrix)
    threshold = max_value / 2 if max_value > 0 else 0
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            color = "white" if value > threshold else "black"
            ax.text(
                column_index,
                row_index,
                f"{int(value)}" if float(value).is_integer() else f"{value:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    json_path = Path(args.json)
    matrix = load_confusion_matrix(json_path)
    output_path = render_confusion_matrix(matrix, json_path)
    print(f"Saved confusion matrix heatmap to: {output_path}")


if __name__ == "__main__":
    main()
