"""Residual correction on the extension side of an outpainting mask."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def boundary_context(generated, condition, keep):
    """Compute residuals and their support once per image. True denotes a kept pixel."""
    if generated.shape != condition.shape or generated.shape[:2] != keep.shape:
        raise ValueError('Inconsistent image or mask dimensions')
    if not keep.any() or keep.all():
        raise ValueError('Mask must have both keep and generate pixels')
    g = generated.astype(np.float32) / 255.0
    c = condition.astype(np.float32) / 255.0
    k = keep.astype(np.float32)
    residual = (c - g) * k[..., None]
    dist, inds = distance_transform_edt(~keep, return_indices=True)
    nearest = tuple(inds)
    exact = residual[nearest]
    # Normalization excludes gray padding from the residual statistics.
    denom = np.maximum(gaussian_filter(k, 4.0), 1e-8)
    mean = np.stack([gaussian_filter(residual[..., i], 4.0) / denom for i in range(3)], axis=-1)
    second = np.stack([gaussian_filter(residual[..., i] ** 2, 4.0) / denom for i in range(3)], axis=-1)
    std = np.sqrt(np.maximum(second - mean ** 2, 0).mean(axis=-1))
    # Smooth away from the seam, while preserving the actual boundary residual.
    d = np.maximum(dist - 1.0, 0.0).astype(np.float32)
    mix = np.clip(d / 4.0, 0, 1)[..., None]
    local = exact * (1 - mix) + mean[nearest] * mix
    confidence = np.exp(-std[nearest] / 0.06)
    width = 8.0 + 24.0 * confidence
    return g, d, exact, local, width


def harmonize(generated, condition, keep, method, context=None):
    """Return RGB uint8 with the known pixels copied back verbatim."""
    if method == 'paste':
        out = generated.copy()
    else:
        if context is None:
            context = boundary_context(generated, condition, keep)
        g, d, exact, local, adaptive_width = context
        if method == 'fixed16':
            width, correction = 16.0, exact
        elif method == 'fixed32':
            width, correction = 32.0, exact
        elif method == 'smooth32':
            width, correction = 32.0, local
        elif method == 'adaptive':
            width, correction = adaptive_width, local
        else:
            raise ValueError(method)
        u = np.clip(d / width, 0.0, 1.0)
        taper = 0.5 * (1.0 + np.cos(np.pi * u))
        taper = np.where(d < width, taper, 0.0)
        out = np.rint(np.clip(g + taper[..., None] * correction, 0, 1) * 255).astype(np.uint8)
        # Avoid even incidental changes outside the chosen support.
        out[d >= width] = generated[d >= width]
    out[keep] = condition[keep]
    assert np.array_equal(out[keep], condition[keep])
    return out
