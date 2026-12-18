"""Run the application on validation images with the configured checkpoint."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app_rabh as app

CUSTOM_PROMPT = (
    "Outpaint <ref_image_0> into the solid gray areas. "
    "Continue the scene naturally and match its lighting and perspective."
)
# The first and last calls use the same source. Only the prompt changes for source 1.
CASES = [
    ("right16", 0, (384, 512), (0, 0, 16, 0), False, app.PROMPT),
    ("right128", 1, (384, 512), (0, 0, 128, 0), False, app.PROMPT),
    ("left", 2, (384, 512), (128, 0, 0, 0), False, app.PROMPT),
    ("top", 3, (512, 384), (0, 128, 0, 0), False, app.PROMPT),
    ("bottom", 4, (512, 384), (0, 0, 0, 128), False, app.PROMPT),
    ("four_sides", 5, (384, 384), (64, 64, 64, 64), False, app.PROMPT),
    ("custom_prompt", 1, (384, 512), (0, 0, 128, 0), False, CUSTOM_PROMPT),
    ("budget_edge", 7, (512, 512), (0, 0, 256, 0), False, app.PROMPT),
    ("resize", 8, (1728, 2304), (0, 0, 128, 0), True, app.PROMPT),
    ("repeat_right16", 0, (384, 512), (0, 0, 16, 0), False, app.PROMPT),
]

UNALIGNED_CASES = [
    ("left_only", 0, (385, 511), (16, 0, 0, 0), False, app.PROMPT),
    ("right_only", 0, (385, 511), (0, 0, 16, 0), False, app.PROMPT),
    ("top_only", 0, (385, 511), (0, 16, 0, 0), False, app.PROMPT),
    ("bottom_only", 0, (385, 511), (0, 0, 0, 16), False, app.PROMPT),
]


def check_outputs(condition, mask, raw, paste, adaptive):
    c, g, p, a = map(np.asarray, (condition, raw, paste, adaptive))
    keep = np.asarray(mask) == 0
    if not (c.shape == g.shape == p.shape == a.shape):
        raise ValueError("Image sizes differ")
    if not np.array_equal(c[keep], p[keep]) or not np.array_equal(c[keep], a[keep]):
        raise ValueError("Kept pixels changed")
    if not np.array_equal(g[~keep], p[~keep]):
        raise ValueError("Paste changed the extension")
    outside = ~keep & (distance_transform_edt(~keep) - 1 >= 32)
    if not np.array_equal(g[outside], a[outside]):
        raise ValueError("Correction extends beyond the 32 px band")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true")
    group.add_argument("--unaligned", action="store_true", help="Test each side separately on a 385 x 511 image")
    parser.add_argument("--run-name", default="release_smoke")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Expected one directory name")
    out = ROOT / "outputs/app_acceptance" / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    manifest = ROOT / "data/manifests/val_512.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("Expected the validation split")

    records = []
    engine = None
    cases = CASES
    if args.quick:
        cases = [CASES[0], CASES[-1]]
    elif args.unaligned:
        cases = UNALIGNED_CASES
    for name, index, size, pads, resize, prompt in cases:
        row = rows[index]
        with Image.open(ROOT / row["condition"]) as source:
            crop = source.convert("RGB").crop(tuple(row["keep_bbox"]))
            image = crop.resize(size, Image.Resampling.LANCZOS)
        start = time.perf_counter()
        rec = dict(case=name, input_size=list(size), padding=list(pads), prompt=prompt, seed=101)
        try:
            c, m, raw, paste, adaptive, meta = app.generate(image, *pads, resize, prompt, 101)
            check_outputs(c, m, raw, paste, adaptive)
            if not resize:
                left, top, right, bottom = pads
                if c.size != (left + image.width + right, top + image.height + bottom):
                    raise ValueError("Output size does not match the requested margins")
                box = (left, top, left + image.width, top + image.height)
                if not np.array_equal(np.asarray(adaptive.crop(box)), np.asarray(image)):
                    raise ValueError("Original image shifted or changed")
            if engine is None:
                engine = app.ENGINE
            elif app.ENGINE is not engine:
                raise ValueError("Engine not reused")
            folder = out / name
            folder.mkdir()
            labels = ("input", "condition", "mask", "raw", "paste", "adaptive")
            for label, result in zip(labels, (image, c, m, raw, paste, adaptive)):
                result.save(folder / f"{label}.png")
            rec.update(meta, status="success", wall_seconds=time.perf_counter() - start)
            if name == "repeat_right16":
                with Image.open(out / "right16/raw.png") as previous:
                    first = np.asarray(previous.convert("RGB"), dtype=np.float32)
                rec["repeat_raw_mae_0_255"] = float(np.abs(first - np.asarray(raw, np.float32)).mean())
        except Exception as exc:
            rec.update(status="failed", error=repr(exc), wall_seconds=time.perf_counter() - start)
            raise
        finally:
            records.append(rec)
            (out / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
            print(name, rec.get("status"), flush=True)
    print(f"{len(records)} requests completed in {out}")


if __name__ == "__main__":
    main()
