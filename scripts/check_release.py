"""Validate the distributed splits and numeric tables without weights or third-party packages."""
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data/manifests"
RESULTS = ROOT / "docs/result_snapshot"
SPLITS = {"train": 1000, "val": 100, "test": 200}
SUBSETS = {"val_diag_5": 5, "val_selected_20": 20, "val_boundary_confirm_20": 20}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read_rows(name):
    path = MANIFESTS / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_manifests():
    checksums = (ROOT / "configs/public_manifests_sha256.txt").read_text().splitlines()
    expected = {f"{split}_512" for split in SPLITS} | set(SUBSETS)
    require(len(checksums) == len(expected), "Expected six manifest checksums")
    for line in checksums:
        checksum, name = line.split()
        path = ROOT / name
        require(path.parent == MANIFESTS and path.stem in expected, name)
        expected.remove(path.stem)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == checksum, name)

    by_split = {}
    sources, hashes = set(), set()
    for split, count in SPLITS.items():
        rows = read_rows(f"{split}_512")
        require(len(rows) == count, split)
        by_split[split] = {r["sample_id"]: r for r in rows}
        for index, r in enumerate(rows):
            sid = r["sample_id"]
            require(r["split"] == split and sid == f"{split}_{index:06d}", sid)
            src, sha = r["source_image_id"], r["source_sha256"]
            require(re.fullmatch(r"\d{12}", src) and re.fullmatch("[0-9a-f]{64}", sha), sid)
            require(src not in sources and sha not in hashes, f"Repeated image: {sid}")
            sources.add(src)
            hashes.add(sha)
            x0, y0, x1, y1 = r["keep_bbox"]
            require(0 <= x0 < x1 <= 512 and 0 <= y0 < y1 <= 512, sid)
            require(all(v % 16 == 0 for v in r["keep_bbox"]), sid)
            require(r["resolution"] == [512, 512] and "<ref_image_0>" in r["instruction"], sid)
            require(r["mask_ratio"] == 1 - (x1 - x0) * (y1 - y0) / 512**2, sid)
            for key in ("condition", "target", "mask"):
                require(r[key] == f"data/processed/512/{split}/{key}s/{sid}.png", sid)

    sets = {}
    for name, count in SUBSETS.items():
        rows = read_rows(name)
        sets[name] = {r["sample_id"] for r in rows}
        require(len(rows) == len(sets[name]) == count, name)
        require(all(by_split["val"].get(r["sample_id"]) == r for r in rows), name)
    diag, selected, confirm = (sets[name] for name in SUBSETS)
    require(not (confirm & (diag | selected)), "Confirmation set overlaps selection or diagnosis")
    print(f"6 manifests, {len(sources)} distinct source IDs and hashes")
    print("Selection / diagnosis overlap:", sorted(diag & selected))
    return by_split


def read_table(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10)


def check_results(test):
    raw = {r["method"]: r for r in read_table("lora_raw_comparison")}
    raw_pairs = read_table("raw_paired_audit")
    drift = read_table("raw_displacement_audit")
    require({r["sample_id"] for r in drift} == set(test) and len(drift) == len(test), "Drift IDs")
    for name in ("base", "lora"):
        means = raw["boundary_test_" + name]
        value = sum(float(r[name]) for r in drift) / len(drift)
        require(close(value, means["displacement_px"]), name)
        for r in raw_pairs:
            require(close(r[name + "_mean"], means[r["metric"]]), r["metric"])
    main = {r["arm"]: r for r in read_table("test_main_2x2")}
    ablation = {(r["model"], r["method"]): r for r in read_table("test_ablation_summary")}
    require(set(main) == set("ABCD") and len(ablation) == 10, "Main or ablation arms")
    for row in main.values():
        ref = ablation[row["model"], row["method"]]
        require(all(row[k] == v for k, v in ref.items()), row["arm"])
    for row in ablation.values():
        require(int(row["samples"]) == len(test) and float(row["exact_preservation_rate"]) == 1, row)

    paired = read_table("test_paired")
    require(len(paired) == 96 and len(raw_pairs) == 6, "Pair count")
    for r in paired + raw_pairs:
        n = int(r.get("samples", r.get("valid_pairs")))
        require(n == len(test) == sum(int(r[k]) for k in ("wins", "ties", "losses")), r)
        require(float(r["ci95_low"]) <= float(r["ci95_high"]), r)
        key, metric = r.get("comparison"), r["metric"]
        if key is None:
            before, after = float(r["base_mean"]), float(r["lora_mean"])
        elif key == "(D-B)-(C-A)":
            a, b, c, d = [float(main[x][metric]) for x in "ABCD"]
            before, after = c - a, d - b
        else:
            model, _, comparison = key.rpartition(": ")
            new, old = comparison.split(" - ")
            values = ablation if model else main
            before = float(values[(model, old) if model else old][metric])
            after = float(values[(model, new) if model else new][metric])
            require(close(before, r["baseline_mean"]) and close(after, r["method_mean"]), r)
            if before:
                require(close((after - before) * 100 / before, r["change_pct"]), r)
        require(close(after - before, r["mean_delta"]), r)

    records = json.loads((RESULTS / "records.json").read_text())
    require([r["case"] for r in records] == ["right16", "repeat_right16"], "App cases")
    require(all(r["status"] == "success" and r["exact_preservation"] for r in records), "App results")
    print("6 CSV tables, 200 drift pairs, 2 app records")
    for row in paired:
        if row["metric"] == "seam_error" and row["comparison"] in ("D - B", "D - A"):
            print(f"{row['comparison']}: {float(row['change_pct']):.2f}% ({row['wins']}/200)")


def main():
    files = [ROOT / "app_rabh.py"]
    for folder in ("scripts", "src", "tests", "evaluation"):
        files.extend((ROOT / folder).glob("*.py"))
    for path in files:
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 11))
    for doc in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if not link.startswith(("https://", "http://", "#")):
                require((doc.parent / link.split("#")[0]).exists(), f"{doc.name} -> {link}")
    config = json.loads((ROOT / "configs/final_experiment.json").read_text())
    selected = json.loads((ROOT / "configs/selected_lora.json").read_text())
    for key in ("model_type", "lora_dir", "lora_scale", "checkpoint_step", "resolution"):
        require(config[key] == selected[key], key)
    require(config["test_samples"] == 200 and config["test_manifest"] == "data/manifests/test_512.jsonl",
            "Test configuration")
    data = check_manifests()
    check_results(data["test"])
    print(f"Checked {len(files)} Python sources and local Markdown links")


if __name__ == "__main__":
    main()
