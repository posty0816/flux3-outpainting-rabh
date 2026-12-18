import argparse
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], required=True)
    args = parser.parse_args()
    df = pd.read_csv(PROJECT / "evaluation" / f"results_{args.split}.csv")
    report_dir = PROJECT / "reports" / args.split

    report_dir.mkdir(parents=True, exist_ok=True)
    metrics = [
        "keep_mse",
        "keep_psnr",
        "keep_ssim",
        "keep_lpips",
        "extend_lpips",
        "displacement_px",
        "scale_error",
        "seam_error",
        "inference_seconds",
        "peak_allocated_gb",
    ]
    metrics = [name for name in metrics if name in df.columns]

    for mode in ["raw", "composite"]:
        subset = df[df["mode"] == mode]
        success = subset[subset["status"] == "success"]
        total = subset.groupby("method").size()
        count = success.groupby("method").size().reindex(total.index, fill_value=0)
        summary = success.groupby("method")[metrics].mean()
        summary = summary.reindex(total.index)
        summary["total_samples"] = total
        summary["success_samples"] = count
        summary["success_rate"] = count / total

        if "matching_success" in df.columns:
            coverage = success.groupby("method")["matching_success"].mean()
            summary["matching_coverage"] = coverage

        if "exact_preservation" in df.columns:
            exact_count = success.groupby("method")["exact_preservation"].sum()
            summary["exact_preservation_rate"] = (
                exact_count.reindex(total.index, fill_value=0) / total
            )

        summary.to_csv(report_dir / f"summary_{mode}.csv")

        for grouping in ["direction", "difficulty"]:
            grouped = success.groupby(["method", grouping])[metrics].mean()

            grouped.to_csv(report_dir / f"by_{grouping}_{mode}.csv")
        print("\n", mode)
        print(summary.round(4))


if __name__ == "__main__":
    main()
