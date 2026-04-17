import argparse
import csv
import json
import random
import re
from pathlib import Path


BLOCK_PATTERN = re.compile(r"(blk_-?\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare train/test log files for this project from the labeled LogHub HDFS_v1 dataset."
    )
    parser.add_argument("--source-dir", type=Path, required=True, help="Path to the HDFS_v1 directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"), help="Output directory.")
    parser.add_argument("--train-normal-blocks", type=int, default=20000)
    parser.add_argument("--test-normal-blocks", type=int, default=1000)
    parser.add_argument("--test-anomaly-blocks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_labels(path: Path) -> tuple[list[str], list[str]]:
    normal_blocks: list[str] = []
    anomaly_blocks: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["Label"] == "Normal":
                normal_blocks.append(row["BlockId"])
            elif row["Label"] == "Anomaly":
                anomaly_blocks.append(row["BlockId"])
    return normal_blocks, anomaly_blocks


def choose_blocks(
    normal_blocks: list[str],
    anomaly_blocks: list[str],
    train_normal_blocks: int,
    test_normal_blocks: int,
    test_anomaly_blocks: int,
    seed: int,
) -> tuple[set[str], set[str], dict]:
    rng = random.Random(seed)

    normal_copy = normal_blocks[:]
    anomaly_copy = anomaly_blocks[:]
    rng.shuffle(normal_copy)
    rng.shuffle(anomaly_copy)

    train_blocks = set(normal_copy[:train_normal_blocks])
    remaining_normal = [block for block in normal_copy if block not in train_blocks]
    test_blocks = set(remaining_normal[:test_normal_blocks] + anomaly_copy[:test_anomaly_blocks])

    manifest = {
        "seed": seed,
        "train_normal_blocks": len(train_blocks),
        "test_normal_blocks": min(test_normal_blocks, len(remaining_normal)),
        "test_anomaly_blocks": min(test_anomaly_blocks, len(anomaly_copy)),
    }
    return train_blocks, test_blocks, manifest


def write_logs(
    raw_log_path: Path,
    train_blocks: set[str],
    test_blocks: set[str],
    train_output: Path,
    test_output: Path,
) -> dict:
    train_lines = 0
    test_lines = 0

    with raw_log_path.open("r", encoding="utf-8", errors="ignore") as src, \
        train_output.open("w", encoding="utf-8") as train_handle, \
        test_output.open("w", encoding="utf-8") as test_handle:
        for line in src:
            match = BLOCK_PATTERN.search(line)
            if not match:
                continue
            block_id = match.group(1)
            stripped = line.strip()
            if block_id in train_blocks:
                train_handle.write(stripped + "\n")
                train_lines += 1
            elif block_id in test_blocks:
                test_handle.write(stripped + "\n")
                test_lines += 1

    return {"train_lines": train_lines, "test_lines": test_lines}


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    labels_path = source_dir / "preprocessed" / "anomaly_label.csv"
    raw_log_path = source_dir / "HDFS.log"
    train_output = output_dir / "train_normal.log"
    test_output = output_dir / "test_mixed.log"
    manifest_path = output_dir / "hdfs_dataset_manifest.json"

    normal_blocks, anomaly_blocks = load_labels(labels_path)
    train_blocks, test_blocks, manifest = choose_blocks(
        normal_blocks=normal_blocks,
        anomaly_blocks=anomaly_blocks,
        train_normal_blocks=args.train_normal_blocks,
        test_normal_blocks=args.test_normal_blocks,
        test_anomaly_blocks=args.test_anomaly_blocks,
        seed=args.seed,
    )
    line_counts = write_logs(raw_log_path, train_blocks, test_blocks, train_output, test_output)

    manifest.update(line_counts)
    manifest.update(
        {
            "source_dir": str(source_dir),
            "labels_path": str(labels_path),
            "raw_log_path": str(raw_log_path),
            "train_output": str(train_output),
            "test_output": str(test_output),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
