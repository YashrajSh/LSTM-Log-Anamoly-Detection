import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from scripts.prepare_hdfs_dataset import BLOCK_PATTERN, choose_blocks, load_labels
from src.log_anomaly.config import get_settings
from src.log_anomaly.dataset import lines_to_events
from src.log_anomaly.inference import InferenceEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained model on the labeled HDFS_v1 mixed test subset."
    )
    parser.add_argument("--source-dir", type=Path, required=True, help="Path to the HDFS_v1 directory.")
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/hdfs_dataset_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/artifacts/evaluation.json"))
    return parser.parse_args()


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_label_lookup(path: Path) -> dict[str, int]:
    label_lookup: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label_lookup[row["BlockId"]] = 1 if row["Label"] == "Anomaly" else 0
    return label_lookup


def collect_test_lines(raw_log_path: Path, test_blocks: set[str], label_lookup: dict[str, int]) -> tuple[list[str], list[int]]:
    lines: list[str] = []
    labels: list[int] = []
    with raw_log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = BLOCK_PATTERN.search(line)
            if not match:
                continue
            block_id = match.group(1)
            if block_id not in test_blocks:
                continue
            lines.append(line.strip())
            labels.append(label_lookup[block_id])
    return lines, labels


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    settings = get_settings()
    engine = InferenceEngine(settings)

    labels_path = args.source_dir / "preprocessed" / "anomaly_label.csv"
    raw_log_path = args.source_dir / "HDFS.log"
    normal_blocks, anomaly_blocks = load_labels(labels_path)
    _, test_blocks, _ = choose_blocks(
        normal_blocks=normal_blocks,
        anomaly_blocks=anomaly_blocks,
        train_normal_blocks=manifest["train_normal_blocks"],
        test_normal_blocks=manifest["test_normal_blocks"],
        test_anomaly_blocks=manifest["test_anomaly_blocks"],
        seed=manifest["seed"],
    )
    label_lookup = build_label_lookup(labels_path)
    lines, line_labels = collect_test_lines(raw_log_path, test_blocks, label_lookup)

    events = lines_to_events(lines)
    window_size = engine.metadata["window_size"]
    token_to_id = engine.metadata["token_to_id"]
    unknown_id = token_to_id.get("<UNK>", 1)
    event_ids = [token_to_id.get(event, unknown_id) for event in events]

    if len(event_ids) <= window_size:
        raise ValueError("Not enough events in the labeled test subset to evaluate.")

    result = engine.analyze_logs(lines)
    threshold = result["threshold"]

    y_true: list[int] = []
    y_pred: list[int] = []
    losses: list[float] = []
    normal_losses: list[float] = []
    anomaly_losses: list[float] = []

    for idx, window in enumerate(result["window_results"]):
        target_label = line_labels[idx + window_size]
        loss = float(window["cross_entropy"])
        prediction = 1 if loss > threshold else 0

        y_true.append(target_label)
        y_pred.append(prediction)
        losses.append(loss)
        if target_label == 1:
            anomaly_losses.append(loss)
        else:
            normal_losses.append(loss)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "test_lines": len(lines),
        "evaluated_windows": len(y_true),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "loss_summary": {
            "overall_mean": float(np.mean(losses)),
            "normal_mean": float(np.mean(normal_losses)) if normal_losses else 0.0,
            "anomaly_mean": float(np.mean(anomaly_losses)) if anomaly_losses else 0.0,
            "overall_p95": percentile(losses, 95),
            "normal_p95": percentile(normal_losses, 95) if normal_losses else 0.0,
            "anomaly_p95": percentile(anomaly_losses, 95) if anomaly_losses else 0.0,
        },
    }
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
