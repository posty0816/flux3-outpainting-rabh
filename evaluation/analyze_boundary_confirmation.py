from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "reports/val/boundary_harmonization"
SEED = 2027
N_BOOTSTRAP = 10000
rng = np.random.default_rng(SEED)
runs = ["confirm20_base", "confirm20_lora"]
methods = ["paste", "fixed16", "fixed32", "smooth32", "adaptive"]
pairs = [
    ("fixed16", "paste"),
    ("fixed32", "paste"),
    ("smooth32", "fixed32"),
    ("adaptive", "paste"),
    ("adaptive", "smooth32"),
    ("adaptive", "fixed16"),
]
metrics = [
    "seam_error",
    "extend_lpips",
    "band_gradient_error",
    "band_gradient_change",
    "changed_extension_ratio",
]


def bootstrap_ci(values):
    values = np.asarray(values, dtype=np.float64)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    boot_means = values[indices].mean(axis=1)

    low, high = np.percentile(boot_means, [2.5, 97.5])

    return float(low), float(high)


def main():
    all_results = []
    reference_ids = None
    for run in runs:
        df = pd.read_csv(ROOT / run / "per_sample.csv")
        baseline_ids = set(df.loc[df["method"] == "paste", "sample_id"])
        assert len(baseline_ids) == 20

        if reference_ids is None:
            reference_ids = baseline_ids
        else:
            assert baseline_ids == reference_ids

        for method in methods:
            part = df[df["method"] == method]
            assert len(part) == 20
            assert set(part["sample_id"]) == baseline_ids
            assert not part["sample_id"].duplicated().any()
            assert part["exact_preservation"].eq(True).all()
        print(run)

        summary = pd.read_csv(ROOT / run / "summary.csv")
        print(summary.round(6).to_string(index=False))

        for new_method, base_method in pairs:
            new = df[df["method"] == new_method].set_index("sample_id")
            base = df[df["method"] == base_method].set_index("sample_id")
            paired = new.join(
                base,
                lsuffix="_new",
                rsuffix="_base",
                how="inner",
                validate="one_to_one",
            )
            assert len(paired) == 20

            for metric in metrics:
                new_values = paired[f"{metric}_new"].to_numpy(dtype=float)
                base_values = paired[f"{metric}_base"].to_numpy(dtype=float)
                assert np.isfinite(new_values).all()
                assert np.isfinite(base_values).all()

                delta = new_values - base_values

                low, high = bootstrap_ci(delta)
                wins = int((delta < -1e-8).sum())
                ties = int((np.abs(delta) <= 1e-8).sum())
                losses = len(delta) - wins - ties
                base_mean = float(base_values.mean())
                change_pct = float(delta.mean() / base_mean * 100) if base_mean != 0 else np.nan

                all_results.append({
                    "run": run,

                    "comparison": f"{new_method} vs {base_method}",
                    "metric": metric,
                    "samples": len(delta),
                    "baseline_mean": base_mean,
                    "method_mean": float(new_values.mean()),
                    "mean_delta": float(delta.mean()),
                    "change_pct": change_pct,

                    "ci95_low": low,

                    "ci95_high": high,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,

                })

    results = pd.DataFrame(all_results)
    output = ROOT / "confirmation_paired.csv"

    results.to_csv(output, index=False)
    key_results = results[
        results["comparison"].isin([
            "adaptive vs paste",
            "smooth32 vs fixed32",
            "adaptive vs smooth32",
        ])

    ]
    columns = [
        "run",
        "comparison",
        "metric",
        "change_pct",
        "ci95_low",
        "ci95_high",
        "wins",
        "ties",
        "losses",
    ]

    print("Paired comparisons")

    print(key_results[columns].round(6).to_string(index=False))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
