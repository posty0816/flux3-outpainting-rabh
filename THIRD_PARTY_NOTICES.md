# Third-party components

## Hugging Face Diffusers

The training entry point comes from [huggingface/diffusers at 6cc7314](https://github.com/huggingface/diffusers/commit/6cc731431fd731086a29a8763b6eef2b19e186a0). The [Apache License 2.0 text](docs/licenses/DIFFUSERS_LICENSE.txt) accompanies the [training patch](docs/diffusers_final.patch).

The patch loads the processor from `text_encoder`, stores target and condition latent modes, prompt embeddings and text IDs on the CPU, and moves each batch back to the training device. It modifies `examples/dreambooth/train_dreambooth_lora_flux3_klein_img2img.py`.

## FLUX 3 Image Klein Base

[Model card and access](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) · [FLUX Kommunity License v1.0](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE.md)

The repository contains neither the base weights nor the trained LoRA adapter. Obtain the base model from Black Forest Labs under the applicable upstream terms.

## COCO 2017

[Dataset](https://cocodataset.org/) · [Terms of use](https://cocodataset.org/dataset/termsofuse.htm)

The manifests identify images in the 2017 validation set and describe the project-specific splits and masks. Source images are obtained separately. Check the terms for individual images before redistributing them.

## Evaluation

The perceptual metric uses [LPIPS](https://github.com/richzhang/PerceptualSimilarity) with the AlexNet backbone. The project does not bundle the network weights.
