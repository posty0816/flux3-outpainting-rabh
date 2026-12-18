import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]


def main():
    manifest = PROJECT / "data/manifests/val_diag_5.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    methods = [
        ("v2_none", "No Constraint"),
        ("v2_weak05", "Weak 0.05"),
        ("v2_weak25", "Weak 0.25"),
        ("v2_decay50", "Decay 0.50"),
        ("v2_early50", "Early 0.50"),
        ("v2_sigma50", "Sigma Window"),
    ]
    output_dir = PROJECT / "reports/figures/constraint_v2"

    output_dir.mkdir(parents=True, exist_ok=True)
    size = 384
    margin = 12
    label_height = 28
    font = ImageFont.load_default()

    for row in rows:
        sample_id = row["sample_id"]
        condition = Image.open(PROJECT / row["condition"]).convert("RGB")

        # 第一行: Condition + Raw
        # 第二行: Target + Composite

        images = {
            "raw": [("Condition", condition)],
            "composite": [("Ground Truth", Image.open(PROJECT / row["target"]).convert("RGB"))],
        }

        for mode in ["raw", "composite"]:
            for method, name in methods:
                path = (
                    PROJECT
                    / "outputs/benchmark/val"
                    / method
                    / "seed101"
                    / mode
                    / f"{sample_id}.png"
                )
                image = Image.open(path).convert("RGB")

                images[mode].append((name, image))
        columns = 7
        canvas_width = columns * (size + margin) + margin
        canvas_height = 2 * (size + label_height + margin) + margin
        canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
        draw = ImageDraw.Draw(canvas)

        for row_index, mode in enumerate(["raw", "composite"]):
            for column, (name, image) in enumerate(images[mode]):
                x = margin + column * (size + margin)
                y = margin + row_index * (size + label_height + margin)

                draw.text((x, y), f"{mode.upper()} | {name}", fill="black", font=font)
                image = image.resize((size, size), Image.Resampling.LANCZOS)

                canvas.paste(image, (x, y + label_height))
        path = output_dir / f"{sample_id}_comparison.png"

        canvas.save(path)
        print("Saved:", path)


if __name__ == "__main__":
    main()
