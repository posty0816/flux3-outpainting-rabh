import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "val", "test"]


def main():
    ids_by_split = {}
    hashes_by_split = {}

    for split in SPLITS:
        path = PROJECT / "data/manifests" / f"{split}_512.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        ids_by_split[split] = set()
        hashes_by_split[split] = set()

        for row in tqdm(records, desc=f"Checking {split}"):
            target = np.asarray(Image.open(PROJECT / row["target"]).convert("RGB"))
            condition = np.asarray(Image.open(PROJECT / row["condition"]).convert("RGB"))
            mask = np.asarray(Image.open(PROJECT / row["mask"]).convert("L"))
            sample_id = row["sample_id"]
            assert target.shape == (512, 512, 3)
            assert condition.shape == target.shape
            assert mask.shape == (512, 512)
            assert set(np.unique(mask)) == {0, 255}

            keep = mask == 0
            generate = mask == 255
            assert np.array_equal(target[keep], condition[keep]), sample_id
            assert np.all(condition[generate] == 128), sample_id

            x1, y1, x2, y2 = row["keep_bbox"]
            expected_mask = np.full(mask.shape, 255, dtype=np.uint8)
            expected_mask[y1:y2, x1:x2] = 0
            assert np.array_equal(mask, expected_mask)
            assert abs(generate.mean() - row["mask_ratio"]) < 1e-8

            ids_by_split[split].add(row["source_image_id"])

            hashes_by_split[split].add(row["source_sha256"])
        print(split, "PASS:", len(records))

    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not (ids_by_split[a] & ids_by_split[b])
            assert not (hashes_by_split[a] & hashes_by_split[b])

    print("All dataset checks passed.")


if __name__ == "__main__":
    main()
