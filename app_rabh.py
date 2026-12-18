"""Compare pixel paste and adaptive correction on one FLUX prediction."""
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.canvas import create_canvas
from src.harmonization import boundary_context, harmonize

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "Outpaint <ref_image_0> by replacing the solid gray areas with a seamless "
    "continuation of the scene. Preserve the existing content, composition, scale, lighting and perspective."
)
MAX_AREA = 512 * 768
MAX_SIDE = 768
ENGINE = None
LOCK = threading.Lock()


def prepare_canvas(image, left, top, right, bottom, allow_resize):
    if image is None:
        raise ValueError("请先上传图片。")
    image = ImageOps.exif_transpose(image).convert("RGB")
    uploaded_size = image.size
    left, top, right, bottom = map(int, (left, top, right, bottom))
    if min(left, top, right, bottom) < 0 or not any((left, top, right, bottom)):
        raise ValueError("扩展量须为非负数，至少选择一个方向。")

    def model_size(w, h):
        return (w + left + right + 15) // 16 * 16, (h + top + bottom + 15) // 16 * 16

    def fits(w, h):
        cw, ch = model_size(w, h)
        return max(cw, ch) <= MAX_SIDE and cw * ch <= MAX_AREA

    if not fits(*image.size):
        if not allow_resize:
            raise ValueError("模型画布对齐后超出限制（最长边 768 px，面积 393216 px²）。请减少扩展量或允许缩小原图。")
        w, h = image.size
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if fits(max(1, int(w * mid)), max(1, int(h * mid))):
                lo = mid
            else:
                hi = mid
        size = max(1, int(w * lo)), max(1, int(h * lo))
        if not fits(*size):
            raise ValueError("缩小图片后画布仍然过大，请减少扩展量。")
        image = image.resize(size, Image.Resampling.LANCZOS)

    condition, mask, bbox = create_canvas(image, left, top, right, bottom)
    cw, ch = condition.size
    mw, mh = model_size(*image.size)
    # Prefer padding into an existing gray margin. The preview never includes this padding.
    x = mw - cw if left and not right else 0
    y = mh - ch if top and not bottom else 0
    meta = {
        "uploaded_size": list(uploaded_size),
        "retained_image_size": list(image.size),
        "resized": image.size != uploaded_size,
        "canvas_size": [cw, ch],
        "model_canvas_size": [mw, mh],
        "model_crop_box": [x, y, x + cw, y + ch],
        "actual_padding": dict(left=left, top=top, right=right, bottom=bottom),
        "keep_bbox": list(bbox),
    }
    return condition, mask, meta


def _model_inputs(condition, mask, meta):
    """Extend edges on unrequested axes without introducing new gray strips."""
    mw, mh = meta["model_canvas_size"]
    if condition.size == (mw, mh):
        return condition, mask
    x0, y0, x1, y1 = meta["model_crop_box"]
    pad = ((y0, mh - y1), (x0, mw - x1))
    rgb = np.pad(np.asarray(condition), (*pad, (0, 0)), mode="edge")
    aligned_mask = np.pad(np.asarray(mask), pad, mode="edge")
    return Image.fromarray(rgb), Image.fromarray(aligned_mask)


def preview(image, left, top, right, bottom, allow_resize):
    try:
        return prepare_canvas(image, left, top, right, bottom, allow_resize)
    except ValueError as error:
        import gradio as gr
        raise gr.Error(str(error)) from error


def config():
    return json.loads((ROOT / "configs/final_experiment.json").read_text())


def get_engine():
    global ENGINE
    if ENGINE is None:
        from src.pipeline import OutpaintEngine
        cfg = config()
        if cfg["boundary_harmonization"]["method"] != "adaptive" or cfg["latent_constraint"]["enabled"]:
            raise RuntimeError("This demo expects RABH with latent constraints disabled")
        ENGINE = OutpaintEngine(
            model_type=cfg["model_type"],
            lora_dir=str(ROOT / cfg["lora_dir"]),
            lora_scale=cfg["lora_scale"],
        )
    return ENGINE


def generate(image, left, top, right, bottom, allow_resize, prompt, seed):
    condition, mask, meta = preview(image, left, top, right, bottom, allow_resize)
    model_condition, model_mask = _model_inputs(condition, mask, meta)
    cfg = config()
    with LOCK:
        engine = get_engine()
        raw, runtime = engine.generate(
            model_condition, model_mask, prompt or PROMPT,
            seed=int(seed), steps=cfg["steps"], strength=0.0, boundary_width=0, schedule="constant",
        )
    # Keep alignment pixels out of the boundary statistics and all displayed images.
    if model_condition.size != condition.size:
        raw = raw.crop(tuple(meta["model_crop_box"]))
    generated = np.asarray(raw.convert("RGB"), dtype=np.uint8)
    original = np.asarray(condition, dtype=np.uint8)
    keep = np.asarray(mask) == 0

    start = time.perf_counter()
    paste = harmonize(generated, original, keep, "paste")
    paste_seconds = time.perf_counter() - start

    start = time.perf_counter()
    context = boundary_context(generated, original, keep)
    adaptive = harmonize(generated, original, keep, "adaptive", context)
    rabh_seconds = time.perf_counter() - start

    changed = np.any(adaptive != generated, axis=-1) & ~keep
    if not np.array_equal(adaptive[keep], original[keep]) or np.any(changed & (context[1] >= 32)):
        raise RuntimeError("RABH changed pixels outside the extension band")
    meta.update(runtime)
    meta.update(
        seed=int(seed), steps=cfg["steps"], lora_scale=cfg["lora_scale"],
        exact_preservation=True, changed_extension_ratio=float(changed.sum() / (~keep).sum()),
        paste_seconds=paste_seconds, rabh_seconds=rabh_seconds,
    )
    return condition, mask, raw, Image.fromarray(paste), Image.fromarray(adaptive), meta


def build_demo():
    import gradio as gr

    with gr.Blocks(title="FLUX 3 Outpainting + RABH") as demo:
        gr.Markdown(
            "# FLUX 3 扩图\n"
            "只需设置想扩展的方向，其余设为 0。预览尺寸即输出尺寸。"
            "若允许缩小原图，回贴时使用预览中的输入像素。"
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="上传图片")
                left = gr.Slider(0, 256, value=0, step=1, label="左侧扩展 / px")
                top = gr.Slider(0, 256, value=0, step=1, label="顶部扩展 / px")
                right = gr.Slider(0, 256, value=128, step=1, label="右侧扩展 / px")
                bottom = gr.Slider(0, 256, value=0, step=1, label="底部扩展 / px")
                resize = gr.Checkbox(value=False, label="画布过大时允许等比缩小原图")
                prompt = gr.Textbox(value=PROMPT, label="扩图指令", lines=4)
                seed = gr.Number(value=101, precision=0, label="Seed")
                preview_btn = gr.Button("预览画布")
                run_btn = gr.Button("生成并对比", variant="primary")
            with gr.Column():
                with gr.Row():
                    condition = gr.Image(label="条件图", type="pil", format="png")
                    mask = gr.Image(label="扩展区掩码", type="pil", format="png")
                raw = gr.Image(label="模型输出 / Raw", type="pil", format="png")
                with gr.Row():
                    paste = gr.Image(label="直接回贴 / Paste", type="pil", format="png")
                    adaptive = gr.Image(label="边界协调 / RABH", type="pil", format="png")
                meta = gr.JSON(label="运行信息")
        inputs = [image, left, top, right, bottom, resize]
        preview_btn.click(preview, inputs, [condition, mask, meta])
        run_btn.click(generate, inputs + [prompt, seed], [condition, mask, raw, paste, adaptive, meta])
    return demo


if __name__ == "__main__":
    build_demo().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=7860)
