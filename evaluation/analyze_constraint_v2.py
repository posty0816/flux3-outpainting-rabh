from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]


def main():
    df = pd.read_csv(PROJECT / "evaluation/results_val.csv")
    methods = ["v2_none", "v2_weak05", "v2_weak25", "v2_decay50", "v2_early50", "v2_sigma50"]
    df = df[df["method"].isin(methods)].copy()
    expected = set(df[(df["method"] == "v2_none") & (df["mode"] == "raw")]["sample_id"])
    assert len(expected) == 5

    # 检查所有实验的完整性
    for method in methods:
        for mode in ["raw", "composite"]:
            part = df[(df["method"] == method) & (df["mode"] == mode)]
            assert len(part) == 5, (method, mode, len(part))
            assert set(part["sample_id"]) == expected
            assert (part["status"] == "success").all()

    raw = df[df["mode"] == "raw"].copy()
    comp = df[df["mode"] == "composite"].copy()
    metrics = [
        "keep_psnr",
        "keep_ssim",
        "keep_lpips",
        "extend_lpips",
        "displacement_px",
        "seam_error",
        "inference_seconds",
    ]
    summary = raw.groupby("method")[metrics].mean().reindex(methods)
    summary = summary.rename(columns={"seam_error": "raw_seam"})
    summary["composite_seam"] = comp.groupby("method")["seam_error"].mean().reindex(methods)
    summary["exact_preservation_rate"] = (
        comp.groupby("method")
        ["exact_preservation"].mean()
        .reindex(methods)
    )
    print("V2 CONSTRAINT COMPARISON")

    print(summary.round(6).to_string())

    # 相对于同一个LoRA、无约束基线的变化
    delta = summary.subtract(summary.loc["v2_none"])
    print("DIFFERENCE FROM NO CONSTRAINT")

    print(delta.round(6).to_string())

    # 逐样本配对比较
    merged = raw[["method", "sample_id", "keep_psnr", "keep_lpips", "extend_lpips"]].merge(
        comp[
            ["method", "sample_id", "seam_error"]
        ].rename(columns={"seam_error": "composite_seam"}),
        on=["method", "sample_id"],
        validate="one_to_one",
    )
    base = merged[merged["method"] == "v2_none"].drop(columns="method")
    paired_results = []

    for method in methods[1:]:
        current = merged[merged["method"] == method].drop(columns="method")
        paired = current.merge(
            base,
            on="sample_id",
            suffixes=("_new", "_base"),
            validate="one_to_one",
        )
        assert len(paired) == 5

        result = {"method": method, "paired_samples": len(paired)}

        for metric in ["keep_psnr", "keep_lpips", "extend_lpips", "composite_seam"]:
            diff = paired[f"{metric}_new"] - paired[f"{metric}_base"]

            if metric == "keep_psnr":
                improved = diff > 1e-8
            else:
                improved = diff < -1e-8
            result[f"{metric}_wins"] = int(improved.sum())
            result[f"{metric}_mean_delta"] = float(diff.mean())

        paired_results.append(result)
    paired_df = pd.DataFrame(paired_results).set_index("method")
    print("PAIRED SAMPLE RESULTS")

    print(paired_df.round(6).to_string())
    out = PROJECT / "reports/val"

    out.mkdir(parents=True, exist_ok=True)

    summary.to_csv(out / "constraint_v2_comparison.csv")

    delta.to_csv(out / "constraint_v2_delta.csv")

    paired_df.to_csv(out / "constraint_v2_paired.csv")
    print("\nReports saved:", out)


if __name__ == "__main__":
    main()
