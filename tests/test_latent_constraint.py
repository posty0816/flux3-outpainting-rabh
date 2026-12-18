import numpy as np
import torch
from PIL import Image
from src.latent_constraint import (
    blend_latents,
    reference_at_sigma,
    make_keep_weight,
    prepare_latent_weight,
)


def test_zero_strength():
    z = torch.randn(1, 128, 4, 4)
    ref = torch.randn_like(z)
    weight = torch.ones(1, 1, 4, 4)
    result = blend_latents(z, ref, weight, strength=0)
    assert torch.equal(result, z)


def test_full_keep():
    z = torch.randn(1, 128, 4, 4)
    ref = torch.randn_like(z)
    weight = torch.ones(1, 1, 4, 4)
    result = blend_latents(z, ref, weight)
    assert torch.equal(result, ref)


def test_full_generate():
    z = torch.randn(1, 128, 4, 4)
    ref = torch.randn_like(z)
    weight = torch.zeros(1, 1, 4, 4)
    result = blend_latents(z, ref, weight)
    assert torch.equal(result, z)


def test_sigma_zero():
    ref = torch.randn(1, 128, 4, 4)
    noise = torch.randn_like(ref)
    result = reference_at_sigma(ref, noise, 0)
    assert torch.equal(result, ref)


def test_sigma_one():
    ref = torch.randn(1, 128, 4, 4)
    noise = torch.randn_like(ref)
    result = reference_at_sigma(ref, noise, 1)
    assert torch.equal(result, noise)


def test_mask_alignment():
    mask = np.full((64, 64), 255, dtype=np.uint8)
    mask[:, :32] = 0
    keep = make_keep_weight(Image.fromarray(mask))
    weight = prepare_latent_weight(keep, latent_height=4, latent_width=4)
    assert weight.shape == (1, 1, 4, 4)
    assert torch.all(weight[:, :, :, :2] == 1)
    assert torch.all(weight[:, :, :, 2:] == 0)


def test_soft_mask():
    mask = np.full((64, 64), 255, dtype=np.uint8)
    mask[:, :32] = 0
    weight = make_keep_weight(Image.fromarray(mask), boundary_width=16)
    assert np.all(weight[:, 32:] == 0)
    assert weight[32, 0] == 1
    assert 0 < weight[32, 31] < 1
