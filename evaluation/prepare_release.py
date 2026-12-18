"""Check local predictions, regenerate figures or export images for review."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"A": ("base", "paste"), "B": ("lora", "paste"),
        "C": ("base", "adaptive"), "D": ("lora", "adaptive")}
METHODS = ["paste", "fixed16", "fixed32", "smooth32", "adaptive"]


def manifest(root):
    source = root / "data/manifests/test_512.jsonl"
    rows = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    if (len(rows) != 200 or any(r["split"] != "test" for r in rows)
            or len({r["sample_id"] for r in rows}) != len(rows)):
        raise ValueError("Expected 200 unique test predictions")
    return rows


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def prediction(root, model, method, sid):
    return root / "outputs/boundary_harmonization" / f"test200_{model}" / method / f"{sid}.png"


def verify(root):
    from scipy.ndimage import distance_transform_edt

    rows = manifest(root)
    ids = {r["sample_id"] for r in rows}
    reports = root / "reports/test/boundary_harmonization"
    for model in ("base", "lora"):
        folder = root / f"outputs/benchmark/test/boundary_test_{model}/seed101"
        records = [json.loads(p.read_text()) for p in (folder / "records").glob("*.json")]
        config = json.loads((folder / "config.json").read_text())
        if (len(records) != len(ids) or {r["sample_id"] for r in records} != ids
                or not all(r["status"] == "success" for r in records)
                or set(config["sample_ids"]) != ids):
            raise ValueError(f"{model} has missing, repeated or failed predictions")
        df = pd.read_csv(reports / f"test200_{model}" / "per_sample.csv")
        if (len(df) != 1000 or set(df.method) != set(METHODS)
                or df.duplicated(["sample_id", "method"]).any()):
            raise ValueError(f"{model} has incomplete method coverage")
        for method in METHODS:
            files = prediction(root, model, method, "_").parent.glob("*.png")
            if {p.stem for p in files} != ids or set(df[df.method == method].sample_id) != ids:
                raise ValueError(f"{model}/{method} has inconsistent sample IDs")

        for row in rows:
            sid = row["sample_id"]
            raw = rgb(folder / "raw" / f"{sid}.png")
            condition, target = rgb(root / row["condition"]), rgb(root / row["target"])
            with Image.open(root / row["mask"]) as image:
                mask = np.array(image.convert("L"))
            if set(np.unique(mask)) != {0, 255}:
                raise ValueError(f"{sid} has an invalid mask")
            keep = mask == 0
            if (raw.shape != condition.shape or raw.shape != target.shape
                    or not np.array_equal(condition[keep], target[keep])):
                raise ValueError(f"{sid} has inconsistent inputs")
            outside = ~keep & (distance_transform_edt(~keep) - 1 >= 32)
            for method in METHODS:
                out = rgb(prediction(root, model, method, sid))
                if out.shape != raw.shape or not np.array_equal(out[keep], condition[keep]):
                    raise ValueError(f"{model}/{method}/{sid} changed retained pixels")
                if not np.array_equal(out[outside], raw[outside]):
                    raise ValueError(f"{model}/{method}/{sid} exceeded the correction band")
                if method == "paste":
                    composite = rgb(folder / "composite" / f"{sid}.png")
                    if not np.array_equal(out[~keep], raw[~keep]) or not np.array_equal(out, composite):
                        raise ValueError(f"{model}/{sid} paste mismatch")
        print(f"{model} checked 200 raw and 1000 postprocessed images")


def figures(root, snapshot=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = root / "reports/test"
    saved = root / "docs/result_snapshot"
    source = saved if snapshot else report
    tables = saved if snapshot else report / "boundary_harmonization"
    out = report / ("snapshot_figures" if snapshot else "figures")
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source / "lora_raw_comparison.csv").set_index("method")
    raw = raw.loc[["boundary_test_base", "boundary_test_lora"]]
    main = pd.read_csv(tables / "test_main_2x2.csv").set_index("arm").loc[list(ARMS)]
    ablation = pd.read_csv(tables / "test_ablation_summary.csv")
    paired = pd.read_csv(tables / "test_paired.csv")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=180)
        plt.close(fig)

    def bars(name, labels, values, ylabel):
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        bar = ax.bar(labels, values)
        ax.bar_label(bar, fmt="%.5g", padding=3)
        ax.set_ylabel(ylabel)
        if min(values) >= 0 and max(values) > 0:
            ax.set_ylim(0, max(values) * 1.18)
        else:
            ax.axhline(0)
            ax.margins(y=.18)
        ax.tick_params(axis="x", rotation=12)
        save(fig, name)

    bars("01_raw_keep_psnr", ["Base", "LoRA"], raw.keep_psnr, "Keep PSNR (dB, higher is better)")
    bars("02_raw_keep_lpips", ["Base", "LoRA"], raw.keep_lpips, "Keep LPIPS (lower is better)")
    labels = ["Base + Paste", "LoRA + Paste", "Base + RABH", "LoRA + RABH"]
    bars("03_main_seam", labels, main.seam_error, "Seam error (lower is better)")
    lora = ablation[ablation.model == "lora"].set_index("method").loc[METHODS]
    bars("04_ablation_gradient", METHODS, lora.band_gradient_change, "Band gradient change")
    bars("05_ablation_support", METHODS, 100 * lora.changed_extension_ratio, "Changed extension pixels (%)")

    keys = ["B - A", "C - A", "D - B", "D - C", "D - A"]
    stats = paired[paired.metric == "seam_error"].set_index("comparison").loc[keys]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    y = np.arange(len(stats))
    errors = np.vstack([stats.mean_delta - stats.ci95_low, stats.ci95_high - stats.mean_delta])
    ax.errorbar(stats.mean_delta, y, xerr=errors, fmt="o", capsize=4)
    ax.axvline(0, linestyle="--")
    ax.set_yticks(y, keys)
    ax.invert_yaxis()
    ax.set_xlabel("Paired seam error difference (95% bootstrap CI)")
    save(fig, "06_paired_seam_ci")

    details = tables / "test_main_per_sample.csv"
    if not snapshot and details.exists():
        data = pd.read_csv(details)
        for key in ("direction", "difficulty"):
            group = data.pivot(index=["sample_id", key], columns="arm", values="seam_error")
            means = group.groupby(level=key)[["B", "D"]].mean()
            counts = group.groupby(level=key).size()
            gain = (means.B - means.D) / means.B * 100
            labels = [f"{name} (n={counts[name]})" for name in gain.index]
            bars("07_" + key, labels, gain.to_numpy(), "RABH seam reduction (%)")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = ["verify", "figures", "blind-prepare", "blind-score", "cases"]
    parser.add_argument("command", choices=commands)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--snapshot", action="store_true", help="Plot the distributed CSVs")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.snapshot and args.command != "figures":
        parser.error("--snapshot is only valid for figures")
    if args.command == "verify":
        verify(root)
    elif args.command == "figures":
        figures(root, args.snapshot)
    else:
        if __package__:
            from . import visual_review
        else:
            import visual_review
        if args.command == "blind-prepare":
            visual_review.blind_prepare(root, args.seed, manifest(root), ARMS, prediction)
        elif args.command == "blind-score":
            if args.scores is None:
                parser.error("--scores is required")
            visual_review.blind_score(root, args.scores)
        else:
            visual_review.cases(root, manifest(root), ARMS, prediction)


if __name__ == "__main__":
    main()
