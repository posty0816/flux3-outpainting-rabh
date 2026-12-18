"""Build a new experimental split. For the published split, run restore_dataset.py."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT))

from src.canvas import make_pair

RAW_DIR = PROJECT / "data/raw/val2017"
EXPERIMENT = PROJECT / "data/experiments"
PROCESSED_ROOT = EXPERIMENT / "processed"
MANIFEST_DIR = EXPERIMENT / "manifests"
SPLIT_SEED = 2026
MASK_SEED = 42
GRID = 16
DIRECTIONS = ["left", "right", "top", "bottom", "horizontal", "all"]
DIFFICULTIES = {"easy": 0.18, "medium": 0.32, "hard": 0.48}
INSTRUCTION = (
    "Outpaint <ref_image_0> by replacing the "
    "solid gray areas with a seamless continuation "
    "of the scene. Preserve the existing content, "
    "composition, scale, lighting and perspective."
)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def round_grid(value, size):
    value = int(round(value / GRID)) * GRID

    return max(GRID, min(size - GRID, value))


def scan_images():
    valid = []
    seen = set()

    for path in tqdm(sorted(RAW_DIR.glob("*.jpg")), desc="Scanning images"):
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")

                w, h = img.size

                if min(w, h) < 384:
                    continue
                ratio = w / h

                if not 0.67 <= ratio <= 1.5:
                    continue

                img.load()

                if np.asarray(img).std() < 5:
                    continue
            file_hash = sha256_file(path)

            if file_hash in seen:
                continue

            seen.add(file_hash)

            valid.append({
                "path": str(path),
                "source_image_id": path.stem,
                "sha256": file_hash,
                "width": w,
                "height": h,
            })
        except Exception as error:
            print("Skipped:", path, error)

    return valid


def split_images(images):
    rng = random.Random(SPLIT_SEED)
    smoke_id_file = PROJECT / "outputs/smoke/outpaint/source_image_id.txt"
    reserved_ids = set()

    if smoke_id_file.exists():
        reserved_ids.add(smoke_id_file.read_text().strip())

    # Keep previously viewed images out of the test split.
    extra_file = MANIFEST_DIR / "reserved_val_ids.txt"

    if extra_file.exists():
        reserved_ids.update(
            line.strip()
            for line in extra_file.read_text().splitlines()
            if line.strip()
        )
    reserved = [row for row in images if row["source_image_id"] in reserved_ids]
    remaining = [row for row in images if row["source_image_id"] not in reserved_ids]

    rng.shuffle(remaining)
    val_needed = 100 - len(reserved)
    assert val_needed >= 0

    required = 1000 + 200 + val_needed
    assert len(remaining) >= required, (f"Not enough valid images: {len(images)}")

    return {
        "train": remaining[:1000],
        "val": reserved + remaining[1000:1000 + val_needed],
        "test": remaining[1000 + val_needed: 1000 + val_needed + 200],
    }


def get_bbox(size, direction, ratio):
    cut = round_grid(size * ratio, size)

    if direction == "left":
        return cut, 0, size, size

    if direction == "right":
        return 0, 0, size - cut, size

    if direction == "top":
        return 0, cut, size, size

    if direction == "bottom":
        return 0, 0, size, size - cut

    if direction == "horizontal":
        pad = round_grid(size * ratio / 2, size)

        return pad, 0, size - pad, size

    if direction == "all":
        keep_side = size * (1 - ratio) ** 0.5
        pad = round_grid((size - keep_side) / 2, size)

        return pad, pad, size - pad, size - pad

    raise ValueError(direction)


def build_split(split, rows, size):
    split_root = PROCESSED_ROOT / str(size) / split

    for folder in ["targets", "conditions", "masks"]:
        (split_root / folder).mkdir(parents=True, exist_ok=True)
    manifest = []
    offset = {"train": 0, "val": 10000, "test": 20000}[split]
    rng = random.Random(MASK_SEED + offset)
    combinations = [
        (direction, difficulty)
        for direction in DIRECTIONS
        for difficulty in DIFFICULTIES
    ]
    assignments = [combinations[i % len(combinations)] for i in range(len(rows))]

    rng.shuffle(assignments)

    for i, row in enumerate(tqdm(rows, desc=f"Building {split}")):
        sample_id = f"{split}_{i:06d}"

        direction, difficulty = assignments[i]
        ratio = DIFFICULTIES[difficulty]

        with Image.open(row["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            target = ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)
        bbox = get_bbox(size, direction, ratio)

        condition, mask = make_pair(target, bbox)
        target_path = split_root / "targets" / f"{sample_id}.png"
        condition_path = split_root / "conditions" / f"{sample_id}.png"
        mask_path = split_root / "masks" / f"{sample_id}.png"

        target.save(target_path)
        condition.save(condition_path)
        mask.save(mask_path)
        actual_ratio = float((np.asarray(mask) == 255).mean())

        manifest.append({
            "sample_id": sample_id,
            "source_image_id": row["source_image_id"],
            "source_sha256": row["sha256"],
            "split": split,
            "target": str(target_path.relative_to(PROJECT)),
            "condition": str(condition_path.relative_to(PROJECT)),
            "mask": str(mask_path.relative_to(PROJECT)),
            "keep_bbox": list(bbox),
            "direction": direction,
            "difficulty": difficulty,
            "mask_ratio": actual_ratio,
            "resolution": [size, size],
            "instruction": INSTRUCTION,
        })
    manifest_path = MANIFEST_DIR / f"{split}_{size}.jsonl"

    with manifest_path.open("w") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(split, len(manifest), manifest_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args()
    assert args.resolution % GRID == 0

    if any((MANIFEST_DIR / f"{name}_{args.resolution}.jsonl").exists()
           for name in ("train", "val", "test")):
        raise FileExistsError(f"Existing experiment in {MANIFEST_DIR}")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    images = scan_images()
    print("Valid images:", len(images))
    splits = split_images(images)

    for split, rows in splits.items():
        build_split(split, rows, args.resolution)


if __name__ == "__main__":
    main()
