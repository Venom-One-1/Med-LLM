from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_internal_duplicates(rows: list[dict[str, str]]) -> list[str]:
    counts = Counter(row["image"] for row in rows)
    return sorted([image for image, count in counts.items() if count > 1])


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    train_path = base_dir / "trainLabels.csv"
    test_path = base_dir / "testLabels.csv"

    train_rows = load_rows(train_path)
    test_rows = load_rows(test_path)

    train_images = {row["image"] for row in train_rows}
    cross_duplicates = sorted({row["image"] for row in test_rows if row["image"] in train_images})
    train_internal_duplicates = find_internal_duplicates(train_rows)
    test_internal_duplicates = find_internal_duplicates(test_rows)

    print(f"train_count: {len(train_rows)}")
    print(f"test_count: {len(test_rows)}")
    print(f"cross_duplicate_count: {len(cross_duplicates)}")
    print(f"train_internal_duplicate_count: {len(train_internal_duplicates)}")
    print(f"test_internal_duplicate_count: {len(test_internal_duplicates)}")

    if cross_duplicates:
        print("cross_duplicate_images_sample:")
        for image_name in cross_duplicates[:20]:
            print(image_name)

    if train_internal_duplicates:
        print("train_internal_duplicate_images_sample:")
        for image_name in train_internal_duplicates[:20]:
            print(image_name)

    if test_internal_duplicates:
        print("test_internal_duplicate_images_sample:")
        for image_name in test_internal_duplicates[:20]:
            print(image_name)


if __name__ == "__main__":
    main()
