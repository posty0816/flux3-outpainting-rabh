#!/usr/bin/env python3
"""Compare five boundary corrections on saved RGB predictions."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harmonization import boundary_context, harmonize

METHODS = ('paste', 'fixed16', 'fixed32', 'smooth32', 'adaptive')


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8)


def save_rgb(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def seam_metrics(pred, target, keep):
    p = pred.astype(np.float32) / 255.0
    t = target.astype(np.float32) / 255.0
    errors, jumps = [], []
    for axis in (0, 1):
        crossing = np.diff(keep.astype(np.int8), axis=axis) != 0
        pg = np.diff(p, axis=axis)[crossing]
        tg = np.diff(t, axis=axis)[crossing]
        errors.append(np.abs(pg - tg).reshape(-1))
        jumps.append(np.abs(pg).reshape(-1))
    return float(np.concatenate(errors).mean()), float(np.concatenate(jumps).mean())


def band_gradients(pred, target, raw, keep, d):
    # Edges entirely on the generated side, excluding the original seam.
    # Report GT-relative error and deviation from the original generation.
    p, t, g = [v.astype(np.float32) / 255.0 for v in (pred, target, raw)]
    gen = ~keep
    band = gen & (d < 32)
    errors, changes = [], []
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        use = gen[a] & gen[b] & (band[a] | band[b])
        if use.any():
            pg = np.diff(p, axis=axis)[use]
            errors.append(np.abs(pg - np.diff(t, axis=axis)[use]).reshape(-1))
            changes.append(np.abs(pg - np.diff(g, axis=axis)[use]).reshape(-1))
    if not errors:
        return np.nan, np.nan
    return float(np.concatenate(errors).mean()), float(np.concatenate(changes).mean())


def save_boundary_crops(outputs, bbox, outdir, sid):
    x0, y0, x1, y1 = bbox
    h, w = next(iter(outputs.values())).shape[:2]
    # Full-resolution 96-pixel-wide seam strips, no downsampling.
    rects = {}
    if x0 > 0:
        rects['left'] = (max(0, x0-48), y0, min(w, x0+48), y1)
    if x1 < w:
        rects['right'] = (max(0, x1-48), y0, min(w, x1+48), y1)
    if y0 > 0:
        rects['top'] = (x0, max(0, y0-48), x1, min(h, y0+48))
    if y1 < h:
        rects['bottom'] = (x0, max(0, y1-48), x1, min(h, y1+48))
    for side, rect in rects.items():
        crops = [(name, Image.fromarray(array).crop(rect)) for name, array in outputs.items()]
        cw, ch = crops[0][1].size
        # Align the comparison axis with the seam.
        horizontal = side in ('top', 'bottom')
        canvas = Image.new('RGB', (cw, len(crops)*(ch+20)) if horizontal else (len(crops)*(cw+8), ch+20), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (name, crop) in enumerate(crops):
            x, y = (0, i*(ch+20)) if horizontal else (i*(cw+8), 0)
            draw.text((x+2, y+2), name, fill='black')
            canvas.paste(crop, (x, y+20))
        path = outdir / 'seam_crops' / f'{sid}_{side}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)


def extension_lpips(pred, target, bbox, evaluator):
    x0, y0, x1, y1 = bbox
    h, w = pred.shape[:2]
    # Preserve the benchmark partition: top and bottom own the four corners.
    strips = [(0, 0, w, y0), (0, y1, w, h), (0, y0, x0, y1), (x1, y0, w, y1)]
    a, b = Image.fromarray(pred), Image.fromarray(target)
    values, weights = [], []
    for x0, y0, x1, y1 in strips:
        area = (x1 - x0) * (y1 - y0)
        if area > 0:
            rect = (x0, y0, x1, y1)
            values.append(float(evaluator.score(a.crop(rect), b.crop(rect))))
            weights.append(area)
    return float(np.average(values, weights=weights))


def main():
    root = ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/manifests/val_diag_5.jsonl')
    parser.add_argument('--raw-dir', default='outputs/benchmark/val/v2_none/seed101/raw')
    parser.add_argument('--run-name', default='diag5')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Expected one output directory name")
    from evaluation.metrics import LPIPSEvaluator

    rows = [json.loads(s) for s in (root / args.manifest).read_text().splitlines() if s.strip()]
    if not rows or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Manifest empty or duplicated')
    outdir = root / 'outputs/boundary_harmonization' / args.run_name
    if any(row.get('split') != args.split for row in rows):
        raise ValueError('Manifest split does not match --split')
    report = root / 'reports' / args.split / 'boundary_harmonization' / args.run_name
    report.mkdir(parents=True, exist_ok=True)
    evaluator = LPIPSEvaluator(device=args.device)
    results = []
    for row in rows:
        sid = row['sample_id']
        print('Processing', sid, flush=True)
        g = rgb(root / args.raw_dir / f'{sid}.png')
        c = rgb(root / row['condition'])
        with Image.open(root / row['mask']) as m:
            mask = np.asarray(m.convert('L'))
        if not np.isin(mask, (0, 255)).all():
            raise ValueError(f'{sid}: mask is not binary')
        keep = mask == 0
        bbox = tuple(row['keep_bbox'])
        x0, y0, x1, y1 = bbox
        h, w = keep.shape
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f'{sid}: invalid bbox')
        expected = np.zeros_like(keep)
        expected[y0:y1, x0:x1] = True
        if not np.array_equal(keep, expected):
            raise ValueError(f'{sid}: keep mask is not the declared rectangle')
        t0 = time.perf_counter()
        context = boundary_context(g, c, keep)
        setup_seconds = time.perf_counter() - t0
        outputs, elapsed = {}, {}
        for method in METHODS:
            start = time.perf_counter()
            outputs[method] = harmonize(g, c, keep, method, context)
            elapsed[method] = time.perf_counter() - start + (setup_seconds if method != 'paste' else 0)
            save_rgb(outputs[method], outdir / method / f'{sid}.png')
        save_boundary_crops(outputs, bbox, outdir, sid)
        prior = (root / args.raw_dir).parent / 'composite' / f'{sid}.png'
        if prior.is_file() and not np.array_equal(outputs['paste'], rgb(prior)):
            raise ValueError(f'{sid}: baseline does not match existing composite')
        # Read the ground truth only after saving every prediction.
        target = rgb(root / row['target'])
        if target.shape != g.shape or not np.array_equal(target[keep], c[keep]):
            raise ValueError(f'{sid}: target/condition mismatch')
        raw_seam, _ = seam_metrics(g, target, keep)
        for method, pred in outputs.items():
            seam, jump = seam_metrics(pred, target, keep)
            changed = np.any(pred != g, axis=-1) & ~keep
            d = context[1]
            assert not (changed & (d >= 32)).any()
            band_error, band_change = band_gradients(pred, target, g, keep, d)
            results.append(dict(sample_id=sid, method=method, seam_error=seam,
                                band_gradient_error=band_error, band_gradient_change=band_change,
                                raw_seam_error=raw_seam, boundary_jump=jump,
                                extend_lpips=extension_lpips(pred, target, bbox, evaluator),
                                exact_preservation=bool(np.array_equal(pred[keep], c[keep])),
                                changed_extension_ratio=float(changed.sum() / (~keep).sum()),
                                postprocess_seconds=elapsed[method]))
    df = pd.DataFrame(results)
    df.to_csv(report / 'per_sample.csv', index=False)
    summary = df.groupby('method').mean(numeric_only=True).reindex(METHODS)
    base = summary.loc['paste']
    summary['seam_change_pct'] = (summary.seam_error / base.seam_error - 1) * 100 if base.seam_error else np.nan
    summary['extend_change_pct'] = (
        (summary.extend_lpips / base.extend_lpips - 1) * 100 if base.extend_lpips else np.nan
    )
    baseline = df[df.method == 'paste'].set_index('sample_id')
    summary['seam_wins'] = [
        int((df[df.method == method].set_index('sample_id').seam_error
             < baseline.seam_error - 1e-8).sum())
        for method in METHODS
    ]
    summary.to_csv(report / 'summary.csv')
    print(summary.round(6).to_string())
    print('Saved:', report)


if __name__ == '__main__':
    main()
