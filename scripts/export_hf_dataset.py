import json
from pathlib import Path

from datasets import Dataset, Features, Image, Value, load_dataset

PROJECT = Path(__file__).resolve().parents[1]
features = Features({'target': Image(), 'condition': Image(), 'instruction': Value('string')})


def read_records(split):
    manifest = PROJECT / 'data/manifests' / f'{split}_512.jsonl'

    return [json.loads(line) for line in manifest.read_text().splitlines()]


def export(records, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for row in records:
        rows.append({
            "target": {"bytes": (PROJECT / row["target"]).read_bytes(), "path": None},
            "condition": {"bytes": (PROJECT / row["condition"]).read_bytes(), "path": None},
            "instruction": row["instruction"],
        })
    dataset = Dataset.from_list(rows, features=features)

    dataset.to_parquet(str(output_path))
    checked = load_dataset('parquet', data_files={'train': str(output_path)})['train']
    assert len(checked) == len(rows)
    assert checked[0]['target'].size == (512, 512)
    assert checked[0]['condition'].size == (512, 512)
    print('Exported:', output_path, len(dataset))


def main():
    train = read_records("train")

    export(train[:32], PROJECT / 'data/hf_smoke/train.parquet')

    export(train, PROJECT / 'data/hf_outpaint/train.parquet')


if __name__ == "__main__":
    main()
