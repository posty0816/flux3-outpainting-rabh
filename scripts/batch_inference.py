import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path
from PIL import Image
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT))

from src.pipeline import OutpaintEngine
from src.composite import paste_original


def resolve(path):
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT / path


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")

    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))

    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--model", choices=["base", "distilled"], default="base")
    parser.add_argument("--lora-dir", default=None)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--strength", type=float, default=0.0)
    parser.add_argument("--boundary-width", type=int, default=0)
    parser.add_argument(
        "--schedule",
        choices=["constant", "increase", "decrease", "early30", "sigma_window"],
        default="constant",
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("Shard ID must be between zero and num_shards - 1")
    if Path(args.tag).name != args.tag or args.tag in {"", ".", ".."}:
        parser.error("Tag must be a single directory name")

    manifest_path = resolve(args.manifest or (f"data/manifests/{args.split}_512.jsonl"))
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in (manifest_path.read_text().splitlines()) if line.strip()]
    assert all(row["split"] == args.split for row in rows)

    if args.limit is not None:
        rows = rows[:args.limit]
    selected_rows = rows[args.shard_id::args.num_shards]
    output_dir = PROJECT / "outputs/benchmark" / args.split / args.tag / f"seed{args.seed}"

    for folder in ["raw", "composite", "records"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    lora_dir = resolve(args.lora_dir) if args.lora_dir else None
    config = {
        "tag": args.tag,
        "split": args.split,
        "model": args.model,
        "lora_dir": str(lora_dir) if lora_dir else None,
        "lora_scale": args.lora_scale,
        "strength": args.strength,
        "boundary_width": args.boundary_width,
        "schedule": args.schedule,
        "steps": args.steps,
        "seed": args.seed,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "sample_ids": [row["sample_id"] for row in rows],
    }
    config_path = output_dir / "config.json"

    if config_path.exists():
        previous = json.loads(config_path.read_text())

        if previous != config:
            raise RuntimeError("Run config changed. Use a new --tag.")
    else:
        write_json(config_path, config)
    engine = OutpaintEngine(model_type=args.model, lora_dir=lora_dir, lora_scale=args.lora_scale)

    failed = []
    for row in tqdm(selected_rows, desc=args.tag):
        sample_id = row["sample_id"]
        record_path = output_dir / "records" / f"{sample_id}.json"
        raw_path = output_dir / "raw" / f"{sample_id}.png"
        composite_path = output_dir / "composite" / f"{sample_id}.png"
        previous = None

        if record_path.exists():
            previous = json.loads(record_path.read_text())

            if (
                previous["status"] == "success"
                and raw_path.exists()
                and composite_path.exists()
            ):
                continue

            if previous["status"] == "failed" and not args.retry_failed:
                failed.append(sample_id)
                continue
        record = {
            "sample_id": sample_id,
            "source_image_id": row["source_image_id"],
            "method": args.tag,
            "seed": args.seed,
            "attempt": previous.get("attempt", 1) + 1 if previous else 1,
            "status": "failed",
            "error": None,
        }

        try:
            condition = Image.open(PROJECT / row["condition"]).convert("RGB")
            mask = Image.open(PROJECT / row["mask"]).convert("L")

            result, metadata = engine.generate(
                condition=condition,
                mask=mask,
                prompt=row["instruction"],
                seed=args.seed,
                steps=args.steps,
                strength=args.strength,
                boundary_width=args.boundary_width,
                schedule=args.schedule,
            )

            result.save(raw_path)
            composite = paste_original(result, condition, mask)

            composite.save(composite_path)

            record.update(metadata)

            record.update({
                "status": "success",
                "raw_path": str(raw_path),
                "composite_path": str(composite_path),
            })
        except Exception:
            failed.append(sample_id)
            record["error"] = traceback.format_exc()
            print("Failed:", sample_id, record["error"])

        if previous:
            history_path = (
                output_dir
                / "records"
                / (f"{sample_id}.attempt{previous.get('attempt', 1)}.history")
            )

            write_json(history_path, previous)

        write_json(record_path, record)

    if failed:
        raise RuntimeError(f"{len(failed)} failures in {args.tag}. Check records and use --retry-failed.")


if __name__ == "__main__":
    main()
