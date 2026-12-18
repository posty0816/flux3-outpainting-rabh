"""Pair Base and LoRA predictions by test ID and compare the two crop layouts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/test"
TAGS = ("boundary_test_base", "boundary_test_lora")
METRICS = ("keep_psnr", "keep_ssim", "keep_lpips", "extend_lpips", "displacement_px", "seam_error")


def load_arm(data, tag, mode):
    subset = data[data["method"].eq(tag) & data["mode"].eq(mode)]
    frame = subset.set_index("sample_id").sort_index()
    if len(frame) != 200 or not frame.index.is_unique or not frame.status.eq("success").all():
        raise ValueError(f"{tag}/{mode} requires 200 distinct successful predictions")
    if not frame.seed.eq(101).all():
        raise ValueError(f"Unexpected inference seed for {tag}")
    return frame


def paired_metrics(base, lora):
    rng = np.random.default_rng(2027)
    for metric in METRICS:
        x, y = [pd.to_numeric(arm[metric], errors="coerce").to_numpy(float) for arm in (base, lora)]
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            raise ValueError(f"No valid pairs for {metric}")
        x, y = x[ok], y[ok]
        delta = y - x
        draws = rng.integers(0, len(delta), size=(10000, len(delta)))
        low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        higher = metric in ("keep_psnr", "keep_ssim")
        wins = int(np.sum(delta > 1e-8 if higher else delta < -1e-8))
        ties = int(np.sum(np.abs(delta) <= 1e-8))
        yield dict(
            metric=metric, valid_pairs=len(delta), base_mean=x.mean(), lora_mean=y.mean(),
            mean_delta=delta.mean(), ci95_low=low, ci95_high=high,
            wins=wins, ties=ties, losses=len(delta) - wins - ties,
        )


def compare_partitions(data, tag, raw):
    model = tag.removeprefix("boundary_test_")
    table = pd.read_csv(OUT / "boundary_harmonization" / f"test200_{model}" / "per_sample.csv")
    paste = table[table.method.eq("paste")].set_index("sample_id").sort_index()
    composite = load_arm(data, tag, "composite")
    if not (paste.index.equals(raw.index) and composite.index.equals(raw.index)):
        raise ValueError(f"Unmatched postprocessing IDs for {model}")
    audit = pd.DataFrame({
        "raw_extend": raw.extend_lpips,
        "old_paste_extend": composite.extend_lpips,
        "new_paste_extend": paste.extend_lpips,
        "old_paste_seam": composite.seam_error,
        "new_paste_seam": paste.seam_error,
        "direction": raw.direction,
    })
    audit["raw_vs_old_paste_extend"] = audit.raw_extend - audit.old_paste_extend
    audit["new_vs_old_paste_extend"] = audit.new_paste_extend - audit.old_paste_extend
    audit["new_vs_old_paste_seam"] = audit.new_paste_seam - audit.old_paste_seam
    audit.to_csv(OUT / f"{model}_metric_consistency_audit.csv")
    print(model, audit.groupby("direction").new_vs_old_paste_extend.mean())


def main():
    data = pd.read_csv(ROOT / "evaluation/results_test.csv")
    parts = {tag: load_arm(data, tag, "raw") for tag in TAGS}
    base, lora = parts.values()
    if not base.index.equals(lora.index) or not base.source_image_id.equals(lora.source_image_id):
        raise ValueError("Different source or sample IDs")
    if base.source_image_id.nunique() != 200:
        raise ValueError("Repeated source images require clustered resampling")

    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(paired_metrics(base, lora))
    summary.to_csv(OUT / "raw_paired_audit.csv", index=False)
    print(summary.to_string(index=False))
    drift = pd.DataFrame({"base": base.displacement_px, "lora": lora.displacement_px})
    drift.sort_values("base", ascending=False).to_csv(OUT / "raw_displacement_audit.csv")
    print(drift.describe(percentiles=[.5, .9, .95, .99]).to_string())

    # This is the input to the two raw-result figures.
    columns = [*METRICS, "inference_seconds", "peak_allocated_gb"]
    means = [
        {"method": tag, **part[columns].mean().to_dict(), "success_rate": part.status.eq("success").mean()}
        for tag, part in parts.items()
    ]
    pd.DataFrame(means).to_csv(OUT / "lora_raw_comparison.csv", index=False)
    for tag, part in parts.items():
        compare_partitions(data, tag, part)


if __name__ == "__main__":
    main()
