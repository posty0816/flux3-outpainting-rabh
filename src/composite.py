import numpy as np
from PIL import Image


def paste_original(generated, condition, mask):
    generated = generated.convert("RGB")
    condition = condition.convert("RGB")
    mask = mask.convert("L")

    if not (generated.size == condition.size == mask.size):
        raise ValueError("Image sizes do not match.")

    # The white part of the mask takes pixels from the generated image.
    return Image.composite(generated, condition, mask)


def check_preservation(result, condition, mask):
    result = np.asarray(result)
    condition = np.asarray(condition)
    mask = np.asarray(mask)
    keep = mask == 0

    return np.array_equal(result[keep], condition[keep])
