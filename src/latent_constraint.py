import numpy as np
import torch
import torch.nn.functional as F

from scipy.ndimage import distance_transform_edt


def make_keep_weight(mask, boundary_width=0):
    """Map mask pixels to keep weights and optionally soften the inner edge."""
    mask_array = np.asarray(mask.convert("L"))
    keep = (mask_array == 0).astype(np.float32)

    if boundary_width < 0:
        raise ValueError("boundary_width must be >= 0")

    if boundary_width == 0:
        return keep

    if np.all(keep == 1) or np.all(keep == 0):
        return keep

    distance = distance_transform_edt(keep)
    weight = np.clip(distance / boundary_width, 0.0, 1.0)

    return (keep * weight).astype(np.float32)


def prepare_latent_weight(keep_weight, latent_height, latent_width, soft=False):
    weight = torch.from_numpy(keep_weight)[None, None]

    return F.interpolate(
        weight,
        size=(latent_height, latent_width),
        mode="area" if soft else "nearest",
    )


def reference_at_sigma(reference, noise, sigma):
    if reference.shape != noise.shape:
        raise ValueError("Reference and noise shape mismatch")

    return (1.0 - sigma) * reference + sigma * noise


def blend_latents(generated, reference, keep_weight, strength=1.0):
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")

    if strength == 0:
        return generated

    if generated.shape != reference.shape:
        raise ValueError("Generated and reference shape mismatch")

    reference = reference.to(device=generated.device, dtype=generated.dtype)
    weight = keep_weight.to(device=generated.device, dtype=generated.dtype) * strength

    if torch.broadcast_shapes(generated.shape, weight.shape) != generated.shape:
        raise ValueError("Invalid weight shape")

    return generated * (1.0 - weight) + reference * weight


def schedule_strength(index, total, mode="constant", sigma=None):
    """Weight at a zero-based step. sigma_window uses the noise level after the step."""

    if total <= 0:
        raise ValueError("total must be positive")

    if not 0 <= index < total:
        raise ValueError(f"Invalid step index: {index}/{total}")

    progress = index / max(total - 1, 1)

    if mode == "constant":
        return 1.0

    if mode == "increase":
        return 0.3 + 0.7 * progress

    if mode == "decrease":
        return 1.0 - 0.7 * progress

    if mode == "early30":
        active_steps = (3 * total + 9) // 10

        if index < active_steps:
            return 1.0

        return 0.0

    if mode == "sigma_window":
        if sigma is None:
            raise ValueError("sigma_window requires sigma")

        sigma = float(sigma)

        if not 0.0 <= sigma <= 1.0:
            raise ValueError(f"Invalid sigma: {sigma}")

        low = 0.25
        high = 0.85
        center = 0.55

        if sigma <= low or sigma >= high:
            return 0.0

        if sigma <= center:
            return (sigma - low) / (center - low)

        return (high - sigma) / (high - center)

    raise ValueError(f"Unknown schedule: {mode}")
