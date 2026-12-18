"""Generate one README example using the same inference call as the Gradio app."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app_rabh as app

START = "<!-- example:start -->"
END = "<!-- example:end -->"
RIGHT = 128


def read_photo(path):
    with Image.open(path) as photo:
        image = ImageOps.exif_transpose(photo).convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    if min(image.size) < 128:
        raise ValueError("请使用缩放后短边至少为 128 px 的照片。")
    image.info.clear()
    return image


def example_markdown(image, result):
    return f"""| 输入画布 · 灰色为待生成区域 | LoRA + RABH · 向右扩展 {RIGHT} px |
|:---:|:---:|
| ![输入画布](docs/examples/condition.png) | ![右侧扩图结果](docs/examples/rabh.png) |

[输入图](docs/examples/input.png) {image.width} × {image.height} → {result.width} × {result.height}。保留区域与输入图逐像素一致。可用[本次参数](docs/examples/settings.json)在应用中重跑。

<details>
<summary>查看接缝中段的 4 倍放大图</summary>

| 直接回贴 · Paste | 边界协调 · RABH |
|:---:|:---:|
| ![直接回贴局部](docs/examples/paste_detail.png) | ![边界协调局部](docs/examples/rabh_detail.png) |

两图来自同一次推理，取接缝两侧各 64 px。竖直接缝位于图像正中，左半侧为保留区。[查看直接回贴全图](docs/examples/paste.png)

</details>"""


def make_example(path, replace=False):
    output = ROOT / "docs/examples"
    readme = ROOT / "README.md"
    before, start, rest = readme.read_text(encoding="utf-8").partition(START)
    _, end, after = rest.partition(END)
    if not start or not end or START in rest or END in before + after:
        raise ValueError("README.md 中缺少唯一的一对示例标记。")
    if output.is_symlink() or path.resolve().is_relative_to(output.resolve()):
        raise ValueError("请使用仓库外的原始照片，示例目录不能是软链接。")
    if output.exists() and any(output.iterdir()) and not replace:
        raise FileExistsError("docs/examples 已有文件。确认替换当前示例后再加 --replace。")

    image = read_photo(path)
    cfg = app.config()
    condition, _mask, _raw, paste, rabh, meta = app.generate(
        image, 0, 0, RIGHT, 0, False, app.PROMPT, cfg["seed"]
    )
    w, h = image.size
    for result in (condition, paste, rabh):
        if result.size != (w + RIGHT, h) or result.crop((0, 0, w, h)).tobytes() != image.tobytes():
            raise RuntimeError("输出尺寸或保留区像素与输入不匹配。")

    # Use the same fixed region for both methods, independent of their difference.
    box = (w - 64, h // 2 - 48, w + 64, h // 2 + 48)
    images = {"input": image, "condition": condition, "paste": paste, "rabh": rabh}
    for name in ("paste", "rabh"):
        images[name + "_detail"] = images[name].crop(box).resize((512, 384), Image.Resampling.NEAREST)

    settings = {k: meta[k] for k in (
        "actual_padding", "keep_bbox", "canvas_size", "model_canvas_size", "model_crop_box",
        "seed", "steps", "lora_scale", "exact_preservation",
    )}
    settings.update(
        model_type=cfg["model_type"], checkpoint_step=cfg["checkpoint_step"],
        guidance_scale=cfg["guidance_scale"], boundary_harmonization=cfg["boundary_harmonization"],
        prompt=app.PROMPT, input_size=list(image.size), detail_bbox=list(box),
    )
    content = f"{before}{START}\n\n{example_markdown(image, rabh)}\n\n{END}{after}"
    with TemporaryDirectory(dir=ROOT / "docs") as temp:
        stage = Path(temp)
        for name, bitmap in images.items():
            # Save only RGB pixels. Camera metadata and source filenames stay local.
            Image.frombytes("RGB", bitmap.size, bitmap.tobytes()).save(stage / f"{name}.png")
        (stage / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        output.mkdir(exist_ok=True)
        for file in stage.iterdir():
            file.replace(output / file.name)
        preview = stage / "README.md"
        preview.write_text(content, encoding="utf-8")
        preview.replace(readme)
    print(f"已更新 README.md 和 docs/examples/，输入 {w} × {h}，输出 {w + RIGHT} × {h}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="可公开展示的 JPG 或 PNG")
    parser.add_argument("--replace", action="store_true", help="替换上次生成的示例")
    args = parser.parse_args()
    make_example(args.photo, args.replace)
