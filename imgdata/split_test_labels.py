from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path


RANDOM_SEED = 42
VAL_RATIO = 0.4


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def stratified_split(rows: list[dict[str, str]], label_column: str, val_ratio: float, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped_rows[row[label_column]].append(row)

    rng = random.Random(seed)
    val_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    for label in sorted(grouped_rows):
        label_rows = grouped_rows[label]
        shuffled_rows = list(label_rows)
        rng.shuffle(shuffled_rows)
        val_count = round(len(shuffled_rows) * val_ratio)
        val_rows.extend(shuffled_rows[:val_count])
        test_rows.extend(shuffled_rows[val_count:])

    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return val_rows, test_rows


def save_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    source_path = base_dir / "testLabels.csv"
    val_path = base_dir / "valLabels.csv"
    test_split_path = base_dir / "testSplitLabels.csv"

    rows = load_rows(source_path)
    if not rows:
        raise ValueError(f"No rows found in {source_path}")

    fieldnames = list(rows[0].keys())
    val_rows, test_rows = stratified_split(
        rows=rows,
        label_column="level",
        val_ratio=VAL_RATIO,
        seed=RANDOM_SEED,
    )

    save_rows(val_path, val_rows, fieldnames)
    save_rows(test_split_path, test_rows, fieldnames)

    print(f"source_count: {len(rows)}")
    print(f"val_count: {len(val_rows)}")
    print(f"test_count: {len(test_rows)}")
    print(f"seed: {RANDOM_SEED}")


if __name__ == "__main__":
    main()
