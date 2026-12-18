import argparse
import json
import sys
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.model_loader import load_pipeline
from src.reference_encoder import ReferenceEncoder
from src.latent_constraint import make_keep_weight, prepare_latent_weight, reference_at_sigma
from src.scheduler_constraint import use_region_constraint, align_reference
from evaluation.metrics import keep_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    manifest = PROJECT / "data/manifests/val_diag_5.jsonl"
    row = json.loads(manifest.read_text().splitlines()[0])
    sample_id = row["sample_id"]
    condition = Image.open(PROJECT / row["condition"]).convert("RGB")
    partial_mask = Image.open(PROJECT / row["mask"]).convert("L")
    full_mask = Image.new("L", condition.size, 0)
    bbox = tuple(row["keep_bbox"])
    print("Sample ID:", sample_id)
    print("Image size:", condition.size)
    print("Keep bbox:", bbox)

    encoder = ReferenceEncoder(device="cpu")
    reference = encoder.encode(condition)
    print("Reference shape:", reference.shape)
    print("Reference dtype:", reference.dtype)
    print("Reference mean:", reference.mean().item())
    print("Reference std:", reference.std().item())
    assert torch.isfinite(reference).all()

    pipe, manager = load_pipeline("base")
    scheduler = pipe.scheduler
    print("Scheduler:", type(scheduler).__name__)
    print("Scheduler config:", scheduler.config)
    original_step = scheduler.step

    output_dir = PROJECT / "outputs/latent_alignment_diagnosis"

    output_dir.mkdir(parents=True, exist_ok=True)

    condition.save(output_dir / "condition.png")

    partial_mask.save(output_dir / "partial_mask.png")

    full_mask.save(output_dir / "full_mask.png")
    all_records = []


    def get_sample(output):
        if hasattr(output, "prev_sample"):
            return output.prev_sample

        if isinstance(output, tuple):
            return output[0]

        raise TypeError(f"Unknown scheduler output: {type(output)}")


    def region_error(diff, region):
        region = region.expand_as(diff)
        values = diff[region]

        if values.numel() == 0:
            return {"mean": None, "max": None}

        return {"mean": float(values.mean().item()), "max": float(values.max().item())}


    @torch.inference_mode()
    def run_case(name, mask):
        keep = make_keep_weight(mask, boundary_width=0)
        weight_grid = prepare_latent_weight(
            keep,
            reference.shape[-2],
            reference.shape[-1],
            soft=False,
        )
        temporary = {}

        # 记录融合前的原生Scheduler输出
        @wraps(original_step)
        def traced_native_step(*a, **kw):
            result = original_step(*a, **kw)
            temporary["native"] = get_sample(result).detach().clone()

            return result

        scheduler.step = traced_native_step
        records = []

        try:
            with use_region_constraint(
                scheduler,
                reference,
                weight_grid,
                strength=1.0,
                schedule="constant",
            ) as state:
                constrained_step = scheduler.step

                @wraps(constrained_step)
                def traced_constraint_step(*a, **kw):
                    result = constrained_step(*a, **kw)
                    generated = get_sample(result)

                    ref, weight = align_reference(reference, weight_grid, generated)
                    sigma = float(scheduler.sigmas[scheduler.step_index])

                    # 理论上的参考latent
                    expected = reference_at_sigma(
                        ref.float(),
                        state["noise"].float(),
                        sigma,
                    ).to(generated.device, generated.dtype)
                    keep_region = weight == 1
                    generate_region = weight == 0

                    # 保留区域是否等于理论参考latent
                    keep_diff = (generated.float() - expected.float()).abs()

                    # 生成区域是否保持原生Scheduler输出
                    generate_diff = (generated.float() - temporary["native"].float()).abs()
                    keep_error = region_error(keep_diff, keep_region)
                    generate_error = region_error(generate_diff, generate_region)
                    record = {
                        "case": name,
                        "step": state["calls"],
                        "sigma": sigma,
                        "latent_shape": str(tuple(generated.shape)),
                        "keep_mean_error": keep_error["mean"],
                        "keep_max_error": keep_error["max"],
                        "generate_mean_error": generate_error["mean"],
                        "generate_max_error": generate_error["max"],
                        "finite": bool(torch.isfinite(generated).all().item()),
                    }

                    records.append(record)
                    print(json.dumps(record), flush=True)

                    # 保存最后一次更新后的latent
                    temporary["last_latent"] = generated.detach().float().cpu().clone()

                    return result

                scheduler.step = traced_constraint_step
                result = pipe(
                    prompt=row["instruction"],
                    image=condition,
                    height=condition.height,
                    width=condition.width,
                    num_inference_steps=args.steps,
                    generator=torch.Generator("cpu").manual_seed(args.seed),
                    output="images",
                )[0]
                assert state["calls"] == args.steps
        finally:
            scheduler.step = original_step
        assert records, "No scheduler records"
        assert abs(records[-1]["sigma"]) < 1e-5

        result.save(output_dir / f"{name}.png")

        torch.save(temporary["last_latent"], output_dir / f"{name}_latent.pt")

        all_records.extend(records)

        return result

    print("\nFULL KEEP")
    full_result = run_case("full_keep", full_mask)

    print("\nPARTIAL KEEP")
    partial_result = run_case("partial_keep", partial_mask)

    vae_path = PROJECT / "outputs/vae_diagnosis" / f"{sample_id}_vae.png"
    vae_result = Image.open(vae_path).convert("RGB")

    vae_result.save(output_dir / "vae_reconstruction.png")
    pred = np.asarray(full_result, dtype=np.float32)
    gt = np.asarray(vae_result, dtype=np.float32)
    assert pred.shape == gt.shape

    diff = np.abs(pred - gt)
    comparison = {
        "sample_id": sample_id,
        "full_keep_vs_vae_mae": float(diff.mean()),
        "full_keep_vs_vae_max_error": float(diff.max()),
        "full_keep_vs_vae_mse": float(((pred - gt) ** 2).mean()),
        "full_keep_vs_original": keep_metrics(full_result, condition, bbox),
        "vae_vs_original": keep_metrics(vae_result, condition, bbox),
        "partial_keep_vs_original": keep_metrics(partial_result, condition, bbox),
    }

    Image.fromarray(
        np.clip(diff * 10, 0, 255).astype(np.uint8)
    ).save(output_dir / "full_keep_difference.png")

    df = pd.DataFrame(all_records)

    df.to_csv(output_dir / "scheduler_diagnosis.csv", index=False)

    (
        output_dir / "alignment_summary.json"
    ).write_text(json.dumps(comparison, indent=2, allow_nan=False))
    print("\nALIGNMENT SUMMARY")
    print(json.dumps(comparison, indent=2, allow_nan=False))
    print("\nSaved:", output_dir)


if __name__ == "__main__":
    main()
