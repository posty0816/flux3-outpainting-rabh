import inspect
import math
from contextlib import contextmanager

from src.latent_constraint import blend_latents, reference_at_sigma, schedule_strength


def align_reference(reference_grid, weight_grid, sample):
    """Match the scheduler layout, either BCHW or row-major BNC."""

    if sample.ndim == 4:
        reference = reference_grid
        weight = weight_grid
    elif sample.ndim == 3:
        reference = reference_grid.flatten(2).transpose(1, 2)
        weight = weight_grid.flatten(2).transpose(1, 2)
    else:
        raise RuntimeError(f"Unsupported latent layout: {sample.shape}")

    reference = reference.to(sample.device, sample.dtype)
    weight = weight.to(sample.device, sample.dtype)

    if reference.shape != sample.shape:
        raise RuntimeError(f'Reference {reference.shape} does not match sample {sample.shape}')

    return reference, weight


@contextmanager
def use_region_constraint(
    scheduler,
    reference_grid,
    weight_grid,
    strength=1.0,
    schedule="constant",
):
    """Apply reference blending after each update and restore step on exit."""

    if strength == 0:
        yield {"calls": 0, "sigmas": []}

        return

    original_step = scheduler.step
    signature = inspect.signature(original_step)
    state = {"calls": 0, "noise": None, "reference": None, "weight": None, "sigmas": []}

    def constrained_step(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        sample = bound.arguments.get("sample")

        if sample is None:
            raise RuntimeError("Scheduler sample not found")

        # Reuse the initial noise when moving the reference to the next sigma.
        if state["calls"] == 0:
            sigma_start = float(scheduler.sigmas[0])

            if not math.isclose(sigma_start, 1.0, abs_tol=1e-5):
                raise RuntimeError(
                    "Initial sigma is not 1. "
                    "Inspect actual noise initialization."
                )
            state["noise"] = sample.detach().clone()

            reference, weight = align_reference(reference_grid, weight_grid, sample)
            state["reference"] = reference
            state["weight"] = weight

        output = original_step(*args, **kwargs)

        if hasattr(output, "prev_sample"):
            generated = output.prev_sample
        elif isinstance(output, tuple):
            generated = output[0]
        else:
            raise RuntimeError("Unsupported scheduler output")

        # The scheduler advances its index before returning prev_sample.
        next_index = scheduler.step_index
        sigma = float(scheduler.sigmas[next_index])

        if not 0 <= sigma <= 1:
            raise RuntimeError(f"Unexpected sigma: {sigma}")

        ref_noisy = reference_at_sigma(
            state["reference"].float(),
            state["noise"].float(),
            sigma,
        ).to(generated.device, generated.dtype)
        total_steps = len(scheduler.timesteps)

        current_strength = (
            strength
            * schedule_strength(state["calls"], total_steps, mode=schedule, sigma=sigma)
        )

        state.setdefault("strengths", []).append(float(current_strength))
        result = blend_latents(generated, ref_noisy, state["weight"], strength=current_strength)

        state["calls"] += 1
        state["sigmas"].append(sigma)

        if hasattr(output, "prev_sample"):
            output.prev_sample = result

            return output

        return (result,) + output[1:]

    scheduler.step = constrained_step

    try:
        yield state
    finally:
        scheduler.step = original_step
        state["noise"] = None
        state["reference"] = None
        state["weight"] = None
