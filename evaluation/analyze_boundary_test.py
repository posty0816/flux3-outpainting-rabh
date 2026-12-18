#!/usr/bin/env python3
"""Paired analysis of frozen boundary methods, on the held-out test split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ['paste', 'fixed16', 'fixed32', 'smooth32', 'adaptive']
METRICS = [
    "seam_error", "extend_lpips", "band_gradient_error", "band_gradient_change",
    "changed_extension_ratio", "boundary_jump", "postprocess_seconds",
]
PAIRS = [
    ("fixed16", "paste"), ("fixed32", "paste"), ("smooth32", "fixed32"),
    ("adaptive", "smooth32"), ("adaptive", "fixed16"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    path = root / "data/manifests/test_512.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    ids = [r['sample_id'] for r in rows]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError('Expected 200 unique test sample IDs')
    manifest = pd.DataFrame(rows).set_index('sample_id').loc[ids]

    # Cluster duplicate source IDs or hashes before drawing the bootstrap samples.
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in [('id', str(row['source_image_id'])), ('sha', row.get('source_sha256'))]:
            if not key[1]:
                continue
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    cluster = np.array([find(i) for i in range(len(ids))])
    _, inv = np.unique(cluster, return_inverse=True)
    n_groups = int(inv.max()+1)
    counts = np.bincount(inv)
    rng = np.random.default_rng(2027)
    draws = rng.integers(0, n_groups, size=(args.bootstrap, n_groups))
    den = counts[draws].sum(axis=1)
    out = root / 'reports/test/boundary_harmonization'
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    summary = []
    for model in ['base', 'lora']:
        df = pd.read_csv(out / f'test200_{model}' / 'per_sample.csv')
        if set(df['method']) != set(METHODS) or len(df) != 200 * len(METHODS):
            raise ValueError(f'{model}: unexpected methods or row count')
        for m in METHODS:
            part = df[df.method == m].set_index('sample_id')
            if not part.index.is_unique or set(part.index) != set(ids):
                raise ValueError(f'{model}/{m}: sample IDs mismatch')
            part = part.loc[ids]
            if not part.exact_preservation.astype(str).str.lower().isin(['true', '1', '1.0']).all():
                raise ValueError(f'{model}/{m}: original pixels changed')
            if not np.isfinite(part[METRICS].to_numpy(dtype=float)).all():
                raise ValueError(f'{model}/{m}: non-finite metrics')
            data[model, m] = part
            summary.append({
                "model": model, "method": m, "samples": len(part),
                "exact_preservation_rate": 1.0, **part[METRICS].mean().to_dict(),
            })
    ablation = pd.DataFrame(summary)
    ablation.to_csv(out / 'test_ablation_summary.csv', index=False)
    labels = {'A':('base', 'paste'), 'B':('lora', 'paste'), 'C':('base', 'adaptive'), 'D':('lora', 'adaptive')}
    arms = ablation.set_index(["model", "method"], drop=False)
    main_table = pd.DataFrame([
        {"arm": arm, **arms.loc[spec].to_dict()} for arm, spec in labels.items()
    ])
    main_table.to_csv(out / 'test_main_2x2.csv', index=False)
    records = []

    def add(label, metric, delta, baseline=None, after=None):
        delta = np.asarray(delta, dtype=float)
        sums = np.bincount(inv, weights=delta)
        boot = sums[draws].sum(axis=1) / den
        low, high = np.percentile(boot, [2.5, 97.5])
        mean = float(delta.mean())
        b = float(np.mean(baseline)) if baseline is not None else np.nan
        records.append(dict(
            comparison=label, metric=metric, samples=len(delta), source_clusters=n_groups,
            baseline_mean=b, method_mean=float(np.mean(after)) if after is not None else np.nan,
            mean_delta=mean, change_pct=100 * mean / b if np.isfinite(b) and b != 0 else np.nan,
            ci95_low=low, ci95_high=high, wins=int((delta < -1e-8).sum()),
            ties=int((np.abs(delta) <= 1e-8).sum()), losses=int((delta > 1e-8).sum()),
        ))

    # Count decreases. A decrease in modification extent alone says little about visual quality.
    for metric in METRICS[:-1]:
        values = {a: data[k][metric].to_numpy() for a, k in labels.items()}
        for new, old in [('B', 'A'), ('C', 'A'), ('D', 'B'), ('D', 'C'), ('D', 'A')]:
            add(f'{new} - {old}', metric, values[new] - values[old], values[old], values[new])
        add('(D-B)-(C-A)', metric, (values['D']-values['B'])-(values['C']-values['A']))
        for model in ['base', 'lora']:
            for new, old in PAIRS:
                a, b = data[model, new][metric].to_numpy(), data[model, old][metric].to_numpy()
                add(f'{model}: {new} - {old}', metric, a - b, b, a)
    paired = pd.DataFrame(records)
    paired.to_csv(out / 'test_paired.csv', index=False)
    # Save individual sample effects for failure analysis and subgroup summaries.
    details = []
    for a, k in labels.items():
        part = data[k][METRICS].copy().join(manifest[['direction', 'difficulty', 'source_image_id']])
        part['arm'] = a
        details.append(part.reset_index())
    detail = pd.concat(details, ignore_index=True)
    detail.to_csv(out / 'test_main_per_sample.csv', index=False)
    for group in ['direction', 'difficulty']:
        detail.groupby(['arm', group])[METRICS].agg(['mean', 'count']).to_csv(out / f'test_by_{group}.csv')
    failures = pd.DataFrame({
        "sample_id": ids,
        "base_seam_delta": seam_delta(data, "base"),
        "lora_seam_delta": seam_delta(data, "lora"),
    })
    failures.sort_values("lora_seam_delta", ascending=False).to_csv(
        out / "test_failure_ranking.csv", index=False
    )
    print("Test samples:", len(ids), "Source clusters:", n_groups)
    print(main_table.round(6).to_string(index=False))
    print(paired[paired.metric == "seam_error"].head(6).round(6).to_string(index=False))
    print("Saved:", out)


def seam_delta(data, model):
    adaptive = data[model, "adaptive"].seam_error.to_numpy()
    paste = data[model, "paste"].seam_error.to_numpy()
    return adaptive - paste


if __name__ == "__main__":
    main()
