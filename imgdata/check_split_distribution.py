from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize_levels(path: Path, label_column: str = "level") -> None:
    rows = load_rows(path)
    total = len(rows)
    counts = Counter(int(row[label_column]) for row in rows)

    print(f"[{path.name}]")
    print(f"total: {total}")
    for level in sorted(counts):
        count = counts[level]
        ratio = count / total if total else 0.0
        print(f"level {level}: count={count}, ratio={ratio:.6f}")
    print()


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    summarize_levels(base_dir / "trainLabels.csv")
    summarize_levels(base_dir / "valLabels.csv")
    summarize_levels(base_dir / "testSplitLabels.csv")


if __name__ == "__main__":
    main()
