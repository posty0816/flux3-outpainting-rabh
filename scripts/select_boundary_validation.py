import json
import random
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT / "data/manifests"
SEED = 2027
NUM_SAMPLES = 20


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    rng = random.Random(SEED)
    all_rows = read_jsonl(MANIFEST_DIR / 'val_512.jsonl')

    used_rows = read_jsonl(MANIFEST_DIR / "val_selected_20.jsonl")
    used_rows += read_jsonl(MANIFEST_DIR / "val_diag_5.jsonl")
    used_ids = {row['sample_id'] for row in used_rows}
    used_sources = {str(row['source_image_id']) for row in used_rows}
    used_hashes = {row['source_sha256'] for row in used_rows if row.get('source_sha256')}

    remaining = [
        row for row in all_rows
        if row["sample_id"] not in used_ids
        and str(row["source_image_id"]) not in used_sources
        and row["source_sha256"] not in used_hashes
    ]
    print("Total validation samples:", len(all_rows))
    print("Previously used samples:", len(used_ids))
    print("Remaining samples:", len(remaining))

    if len(remaining) < NUM_SAMPLES:
        raise RuntimeError('Insufficient independent validation samples')

    groups = defaultdict(list)

    for row in remaining:
        key = (row['direction'], row['difficulty'])

        groups[key].append(row)

    for group in groups.values():
        rng.shuffle(group)

    keys = sorted(groups.keys())

    rng.shuffle(keys)

    selected = []
    selected_sources = set()
    selected_hashes = set()

    while len(selected) < NUM_SAMPLES:
        progress = False

        for key in keys:
            while groups[key]:
                row = groups[key].pop()
                source = str(row["source_image_id"])
                sha = row.get("source_sha256")

                if source in selected_sources:
                    continue

                if sha and sha in selected_hashes:
                    continue

                selected.append(row)

                selected_sources.add(source)

                if sha:
                    selected_hashes.add(sha)
                progress = True

                break

            if len(selected) == NUM_SAMPLES:
                break

        if not progress:
            raise RuntimeError('Unable to select enough unique sources')

    assert len(selected) == NUM_SAMPLES

    assert not {r['sample_id'] for r in selected} & used_ids

    assert not selected_sources & used_sources

    assert not selected_hashes & used_hashes

    output = MANIFEST_DIR / 'val_boundary_confirm_20.jsonl'

    if selected != read_jsonl(output):
        raise ValueError(f"Confirmation sample differs from {output}")
    print("Reproduced the 20 confirmation IDs and their order")


if __name__ == "__main__":
    main()
