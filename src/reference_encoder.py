from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from diffusers import AutoencoderKLFlux2

PROJECT = Path(__file__).resolve().parents[1]


class ReferenceEncoder:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        model_path = PROJECT / "models/flux3-klein-base"
        self.vae = (
            AutoencoderKLFlux2.from_pretrained(
                str(model_path),
                subfolder="vae",
                torch_dtype=torch.float32,
                local_files_only=True,
            )
            .to(self.device)
            .eval()
        )

        self.vae.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, image):
        image = image.convert("RGB")

        w, h = image.size

        if w % 16 != 0 or h % 16 != 0:
            raise ValueError("Image must be aligned to 16 pixels")

        array = np.asarray(image, dtype=np.float32)
        pixels = torch.from_numpy(array).permute(2, 0, 1)[None].to(self.device)
        pixels = pixels / 127.5 - 1.0

        # Use the posterior mode so repeated encodes agree.
        latent = self.vae.encode(pixels).latent_dist.mode()
        expected_raw_shape = 1, 32, h // 8, w // 8

        if tuple(latent.shape) != expected_raw_shape:
            raise RuntimeError(f"Unexpected raw latent shape: {latent.shape}")

        latent = F.pixel_unshuffle(latent, downscale_factor=2)

        # Normalize the 128 channels after packing 2x2 patches.
        bn = self.vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1)
        std = (bn.running_var + self.vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
        latent = (latent - mean) / std
        expected_shape = 1, 128, h // 16, w // 16

        if tuple(latent.shape) != expected_shape:
            raise RuntimeError(f"Unexpected normalized latent: {latent.shape}")

        return latent.cpu()
