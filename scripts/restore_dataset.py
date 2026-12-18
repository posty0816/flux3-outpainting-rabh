"""Rebuild frozen targets, conditions and masks from the original COCO JPEGs."""
import argparse
import hashlib
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_release import SPLITS, check_manifests
from src.canvas import make_pair


def rebuild(row, source_dir, root):
    source = source_dir / (row["source_image_id"] + ".jpg")
    if hashlib.sha256(source.read_bytes()).hexdigest() != row["source_sha256"]:
        raise ValueError(f"JPEG checksum mismatch: {source}")
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        target = ImageOps.fit(rgb, tuple(row["resolution"]), method=Image.Resampling.LANCZOS)
    condition, mask = make_pair(target, tuple(row["keep_bbox"]))
    for key, image in (("target", target), ("condition", condition), ("mask", mask)):
        dest = root / row[key]
        if dest.exists():
            with Image.open(dest) as previous:
                if (previous.mode != image.mode or previous.size != image.size
                        or previous.tobytes() != image.tobytes()):
                    raise FileExistsError(f"Existing pixels differ: {dest}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            image.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/raw/val2017")
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    args = parser.parse_args()
    by_split = check_manifests()
    for name, rows in by_split.items():
        if args.split in (name, "all"):
            for row in rows.values():
                rebuild(row, args.source_dir, ROOT)
            print(f"{name}: {len(rows)} images ready")


if __name__ == "__main__":
    main()
