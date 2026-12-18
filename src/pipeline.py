import time
from pathlib import Path

import torch
from src.model_loader import load_pipeline
from src.reference_encoder import ReferenceEncoder
from src.latent_constraint import make_keep_weight, prepare_latent_weight
from src.scheduler_constraint import use_region_constraint


class OutpaintEngine:
    def __init__(self, model_type="base", lora_dir=None, lora_scale=1.0, reference_device="cpu"):
        self.model_type = model_type

        self.pipe, self.manager = load_pipeline(model_type)
        self.reference_encoder = None
        self.reference_device = reference_device
        self.lora_dir = lora_dir
        self.lora_scale = lora_scale

        if lora_dir is not None:
            lora_dir = Path(lora_dir)
            weights = sorted(lora_dir.glob("*.safetensors"))

            if len(weights) != 1:
                raise RuntimeError(f"Expected one LoRA file: {weights}")

            self.pipe.load_lora_weights(
                str(lora_dir),
                weight_name=weights[0].name,
                adapter_name="outpaint",
            )

            self.pipe.set_adapters(["outpaint"], adapter_weights=[lora_scale])

    @torch.inference_mode()
    def generate(
        self,
        condition,
        mask,
        prompt,
        seed=42,
        steps=50,
        strength=0.0,
        boundary_width=0,
        schedule="constant",
    ):
        condition = condition.convert("RGB")
        mask = mask.convert("L")

        if condition.size != mask.size:
            raise ValueError("Condition and mask sizes differ")

        if condition.width % 16 != 0 or condition.height % 16 != 0:
            raise ValueError("Canvas dimensions must be aligned")

        if not 0 <= strength <= 1:
            raise ValueError("Invalid constraint strength")

        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        reference_seconds = 0.0
        constraint_active_steps = 0
        constraint_max_strength = 0.0
        constraint_mean_strength = 0.0
        kwargs = dict(
            prompt=prompt,
            image=condition,
            height=condition.height,
            width=condition.width,
            num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
            output="images",
        )

        if strength == 0:
            image = self.pipe(**kwargs)[0]
        else:
            ref_start = time.perf_counter()

            if self.reference_encoder is None:
                self.reference_encoder = ReferenceEncoder(device=self.reference_device)
            reference = self.reference_encoder.encode(condition)
            keep = make_keep_weight(mask, boundary_width=boundary_width)
            weight = prepare_latent_weight(
                keep,
                reference.shape[-2],
                reference.shape[-1],
                soft=boundary_width > 0,
            )

            torch.cuda.synchronize()
            reference_seconds = time.perf_counter() - ref_start

            with use_region_constraint(
                self.pipe.scheduler,
                reference,
                weight,
                strength=strength,
                schedule=schedule,
            ) as state:
                image = self.pipe(**kwargs)[0]
            strengths = state.get("strengths", [])

            if strengths:
                constraint_active_steps = sum(value > 0 for value in strengths)
                constraint_max_strength = max(strengths)
                constraint_mean_strength = sum(strengths) / len(strengths)
            if state["calls"] != steps:
                raise RuntimeError("Constraint call count mismatch")

            if abs(state["sigmas"][-1]) > 1e-5:
                raise RuntimeError("Final sigma is not zero")

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if image.size != condition.size:
            raise RuntimeError("Unexpected output size")

        metadata = {
            "inference_seconds": elapsed,
            "reference_seconds": reference_seconds,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
            "constraint_active_steps": constraint_active_steps,
            "constraint_max_strength": constraint_max_strength,
            "constraint_mean_strength": constraint_mean_strength,
        }

        return image, metadata
