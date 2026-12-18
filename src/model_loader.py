from pathlib import Path

import torch
from diffusers import ModularPipeline, ComponentsManager

PROJECT = Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    "base": PROJECT / "models/flux3-klein-base",
    "distilled": PROJECT / "models/flux3-klein-distilled",
}


def load_pipeline(model_type="base"):
    if model_type not in MODEL_PATHS:
        raise ValueError(f"Unknown model: {model_type}")

    model_path = str(MODEL_PATHS[model_type])
    manager = ComponentsManager()
    blocks = ModularPipeline.from_pretrained(model_path).blocks

    blocks.sub_blocks.pop("prompt_upsampler", None)
    pipe = blocks.init_pipeline(model_path, components_manager=manager)

    pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})

    manager.enable_auto_cpu_offload(device="cuda")

    if model_type == "base":
        pipe.guider = pipe.guider.new(guidance_scale=3.5)

    return pipe, manager
