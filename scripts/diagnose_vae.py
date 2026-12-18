import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.reference_encoder import ReferenceEncoder
from evaluation.metrics import keep_metrics, LPIPSEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    encoder = ReferenceEncoder(device=args.device)
    vae = encoder.vae
    perceptual = LPIPSEvaluator(device=args.device)


    @torch.inference_mode()
    def reconstruct(image):
        latent = encoder.encode(image)
        latent = latent.to(device=encoder.device, dtype=torch.float32)

        # 逆向归一化
        bn = vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1)
        std = (bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
        latent = latent * std + mean

        # 逆向Patchify
        latent = F.pixel_shuffle(latent, upscale_factor=2)

        pixels = vae.decode(latent, return_dict=False)[0]
        pixels = pixels.float().clamp(-1, 1).add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8)
        pixels = pixels[0].permute(1, 2, 0).cpu().numpy()
        result = Image.fromarray(pixels)
        assert result.size == image.size

        return result


    def masked_psnr(pred, gt, mask):
        if not mask.any():
            return None

        error = (pred[mask] - gt[mask]) ** 2
        mse = float(error.mean())

        if mse == 0:
            return float("inf")

        return float(-10 * np.log10(mse))

    manifest = PROJECT / "data/manifests/val_diag_5.jsonl"
    selected = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]

    output_dir = PROJECT / "outputs/vae_diagnosis"

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for row in selected:
        sample_id = row["sample_id"]
        print(f"Processing {sample_id}", flush=True)
        condition = Image.open(PROJECT / row["condition"]).convert("RGB")
        mask = Image.open(PROJECT / row["mask"]).convert("L")
        bbox = tuple(row["keep_bbox"])
        reconstructed = reconstruct(condition)

        reconstructed.save(output_dir / f"{sample_id}_vae.png")
        images = {"vae_reconstruction": reconstructed}

        for method in ["smoke_A", "smoke_C", "smoke_D", "smoke_E"]:
            path = PROJECT / "outputs/benchmark/val" / method / "seed101/raw" / f"{sample_id}.png"

            if path.exists():
                images[method] = Image.open(path).convert("RGB")

        keep = np.asarray(mask) == 0
        distance = distance_transform_edt(keep)

        # 区分原图内部和靠近扩展区域的边界
        interior = keep & (distance > 32)
        boundary = keep & (distance <= 32)
        gt_array = np.asarray(condition, dtype=np.float32) / 255.0

        for method, image in images.items():
            metrics = keep_metrics(image, condition, bbox)
            metrics["keep_lpips"] = perceptual.score(image.crop(bbox), condition.crop(bbox))
            pred_array = np.asarray(image, dtype=np.float32) / 255.0
            metrics["interior_psnr"] = masked_psnr(pred_array, gt_array, interior)
            metrics["boundary_psnr"] = masked_psnr(pred_array, gt_array, boundary)

            results.append({"sample_id": sample_id, "method": method, **metrics})

    df = pd.DataFrame(results)
    result_path = output_dir / "vae_diagnosis.csv"

    df.to_csv(result_path, index=False)
    summary = df.groupby("method")[
        ["keep_psnr", "keep_ssim", "keep_lpips", "interior_psnr", "boundary_psnr"]
    ].mean()

    summary.to_csv(output_dir / "vae_summary.csv")
    print("VAE DIAGNOSIS RESULTS")

    print(summary.round(6).to_string())
    print("\nSaved:", result_path)


if __name__ == "__main__":
    main()
