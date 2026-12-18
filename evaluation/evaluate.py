import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT))

from evaluation.metrics import LPIPSEvaluator, evaluate_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = PROJECT / "outputs/benchmark" / args.split
    config_paths = sorted(root.glob("*/seed*/config.json"))

    if not config_paths:
        raise RuntimeError(f"No experiment outputs in {root}")

    perceptual = LPIPSEvaluator(device=args.device)
    all_results = []

    for config_path in config_paths:
        config = json.loads(config_path.read_text())
        run_dir = config_path.parent
        manifest = Path(config["manifest"])
        actual_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

        if actual_hash != config["manifest_sha256"]:
            raise RuntimeError(f"Manifest changed: {manifest}")

        records = (json.loads(line) for line in manifest.read_text().splitlines() if line.strip())
        rows = {row["sample_id"]: row for row in records}
        for sample_id in tqdm(config["sample_ids"], desc=config["tag"]):
            row = rows[sample_id]
            record_path = run_dir / "records" / f"{sample_id}.json"

            if record_path.exists():
                record = json.loads(record_path.read_text())
            else:
                record = {"status": "missing"}

            for mode in ["raw", "composite"]:
                entry = {
                    "method": config["tag"],
                    "sample_id": sample_id,
                    "source_image_id": row["source_image_id"],
                    "seed": config["seed"],
                    "direction": row["direction"],
                    "difficulty": row["difficulty"],
                    "mask_ratio": row["mask_ratio"],
                    "mode": mode,
                    "status": record["status"],
                    "inference_seconds": record.get("inference_seconds"),
                    "peak_allocated_gb": record.get("peak_allocated_gb"),
                }

                if record["status"] == "success":
                    try:
                        image = Image.open(record[f"{mode}_path"]).convert("RGB")
                        target = Image.open(PROJECT / row["target"]).convert("RGB")
                        mask = Image.open(PROJECT / row["mask"]).convert("L")
                        metrics = evaluate_image(
                            image,
                            target,
                            mask,
                            row["keep_bbox"],
                            perceptual,
                        )

                        entry.update(metrics)
                    except Exception as error:
                        entry["status"] = "evaluation_failed"
                        entry["error"] = str(error)

                all_results.append(entry)
    df = pd.DataFrame(all_results)
    path = PROJECT / "evaluation" / f"results_{args.split}.csv"

    df.to_csv(path, index=False)
    print("Saved:", path)
    print("Rows:", len(df))


if __name__ == "__main__":
    main()
