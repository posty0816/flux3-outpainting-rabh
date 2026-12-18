"""Local-only visual review exports. Share the review directory without its answer key."""
import json
import random
import shutil
from collections import defaultdict

import pandas as pd
from PIL import Image


def review_samples(rows, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["direction"], row["difficulty"]].append(row)
    keys = sorted(groups)
    rng.shuffle(keys)
    for group in groups.values():
        rng.shuffle(group)
    selected, sources, hashes = [], set(), set()
    while len(selected) < 30:
        old = len(selected)
        for key in keys:
            while groups[key]:
                row = groups[key].pop()
                src, sha = str(row["source_image_id"]), row.get("source_sha256")
                if src in sources or (sha and sha in hashes):
                    continue
                selected.append(row)
                sources.add(src)
                if sha:
                    hashes.add(sha)
                break
            if len(selected) == 30:
                break
        if len(selected) == old:
            raise ValueError("Insufficient unique source images")
    rng.shuffle(selected)
    return selected


def copy_rgb(source, dest):
    with Image.open(source) as image:
        image.convert("RGB").save(dest)


def blind_prepare(root, seed, rows, arms, prediction):
    out = root / "reports/test/visual_blind"
    out.mkdir(parents=True, exist_ok=False)
    review, private = out / "review", out / "private"
    review.mkdir()
    private.mkdir()
    rng = random.Random(seed)
    mapping, scores = [], []
    for i, row in enumerate(review_samples(rows, rng), 1):
        case = f"case_{i:03d}"
        folder = review / case
        folder.mkdir()
        copy_rgb(root / row["condition"], folder / "condition.png")
        order = list(arms)
        rng.shuffle(order)
        for j, arm in enumerate(order, 1):
            candidate = f"candidate_{j}"
            copy_rgb(prediction(root, *arms[arm], row["sample_id"]), folder / f"{candidate}.png")
            mapping.append(dict(
                case=case, candidate=candidate, arm=arm, sample_id=row["sample_id"],
                direction=row["direction"], difficulty=row["difficulty"],
            ))
            scores.append(dict(case=case, candidate=candidate, boundary_naturalness="",
                               extension_reasonableness="", notes=""))
    pd.DataFrame(mapping).to_csv(private / "key.csv", index=False)
    pd.DataFrame(scores).to_csv(review / "scores_template.csv", index=False)
    protocol = dict(seed=seed, samples=30, arms=4, selection="Round-robin by direction and difficulty")
    (private / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (review / "INSTRUCTIONS.txt").write_text(
        "Compare each candidate with the condition at 100% size. Score every candidate on two axes.\n"
        "Boundary naturalness ranges from 1 (severe seam) to 5 (imperceptible seam).\n"
        "Extension reasonableness ranges from 1 (structural failure) to 5 (coherent continuation).\n"
        "Use 2 for obvious defects, 3 for acceptable results with flaws and 4 for minor defects.\n"
        "Save ratings in a copy of scores_template.csv without looking at the key or target.\n"
    )
    print("Review material", review)


def blind_score(root, scores):
    out = root / "reports/test/visual_blind"
    key, ratings = pd.read_csv(out / "private/key.csv"), pd.read_csv(scores)
    cols = ["boundary_naturalness", "extension_reasonableness"]
    ids = ["case", "candidate"]
    data = key.merge(ratings, on=ids, validate="one_to_one")
    if len(data) != 120 or len(ratings) != len(data):
        raise ValueError("Expected one rating for each of 120 candidates")
    for col in cols:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not data[col].isin([1, 2, 3, 4, 5]).all():
            raise ValueError(f"Invalid 1–5 rating in {col}")
    summary = data.groupby("arm")[cols].agg(["mean", "median", "count"])
    summary.to_csv(out / "blind_summary.csv")
    results = []
    for col in cols:
        values = data.pivot(index="case", columns="arm", values=col)
        for a, b in [("B", "A"), ("C", "A"), ("D", "B"), ("D", "A")]:
            delta = values[a] - values[b]
            results.append(dict(
                metric=col, comparison=f"{a}-{b}", mean_delta=delta.mean(),
                wins=(delta > 0).sum(), ties=(delta == 0).sum(), losses=(delta < 0).sum(),
            ))
    pd.DataFrame(results).to_csv(out / "blind_paired.csv", index=False)
    print(summary)


def cases(root, rows, arms, prediction):
    report = root / "reports/test"
    ranking = pd.read_csv(report / "boundary_harmonization/test_failure_ranking.csv")
    ranks = ranking.sort_values("lora_seam_delta")
    out = report / "case_examples"
    out.mkdir(parents=True, exist_ok=False)
    manifest = {r["sample_id"]: r for r in rows}
    mid = len(ranks) // 2
    groups = [("improved", ranks.iloc[:3]), ("degraded", ranks.iloc[-3:].iloc[::-1]),
              ("median", ranks.iloc[mid - 1:mid + 1])]
    records = []
    for label, part in groups:
        for row in part.itertuples():
            sid = row.sample_id
            folder = out / label / sid
            folder.mkdir(parents=True)
            for key in ("condition", "target"):
                copy_rgb(root / manifest[sid][key], folder / f"{key}.png")
            for arm, spec in arms.items():
                shutil.copy2(prediction(root, *spec, sid), folder / f"{arm}.png")
            crops = root / "outputs/boundary_harmonization/test200_lora/seam_crops"
            for path in crops.glob(f"{sid}_*.png"):
                shutil.copy2(path, folder / path.name)
            records.append(dict(category=label, sample_id=sid,
                                lora_seam_delta=row.lora_seam_delta, visual_notes=""))
    pd.DataFrame(records).to_csv(out / "case_notes.csv", index=False)
    print(out)
