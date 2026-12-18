import json
import random

from pathlib import Path
from collections import defaultdict

PROJECT = Path(__file__).resolve().parents[1]


def main():
    source = PROJECT / "data/manifests/val_512.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    rng = random.Random(2026)
    groups = defaultdict(list)

    for row in rows:
        key = row["direction"], row["difficulty"]

        groups[key].append(row)
    selected = []
    remaining = []

    for key in sorted(groups):
        group = groups[key]

        rng.shuffle(group)

        selected.append(group[0])

        remaining.extend(group[1:])

    rng.shuffle(remaining)

    selected.extend(remaining[:20 - len(selected)])
    assert len(selected) == 20

    output = PROJECT / "data/manifests/val_selected_20.jsonl"

    expected = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    if selected != expected:
        raise ValueError(f"Selection differs from {output}")
    print("Reproduced the 20 validation IDs and their order")


if __name__ == "__main__":
    main()
