import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.log_anomaly.hdfs_templates import load_hdfs_event_traces, trace_to_windows
from src.log_anomaly.model import LSTMLogModel


SOURCE_DIR = Path(
    r"C:\Users\HP\.cache\kagglehub\datasets\ayenuryrr\loghub-hdfs-hadoop-distributed-file-system-data\versions\3\HDFS_v1"
)
TRACE_PATH = SOURCE_DIR / "preprocessed" / "Event_traces.csv"
ARTIFACT_DIR = Path("data/artifacts")
MODEL_PATH = ARTIFACT_DIR / "hdfs_template_model.pt"
METADATA_PATH = ARTIFACT_DIR / "hdfs_template_metadata.json"
SPLIT_PATH = ARTIFACT_DIR / "hdfs_template_split.json"
OUTPUT_PATH = ARTIFACT_DIR / "hdfs_template_evaluation.json"


def score_trace_max(model, trace, token_to_id, window_size, device) -> float:
    sequences, targets = trace_to_windows(trace, token_to_id, window_size)
    if not sequences:
        return 0.0
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for seq, target in zip(sequences, targets):
            features = torch.tensor([seq], dtype=torch.long, device=device)
            target_tensor = torch.tensor([target], dtype=torch.long, device=device)
            logits = model(features)
            loss = loss_fn(logits, target_tensor)
            losses.append(float(loss.item()))
    return max(losses) if losses else 0.0


def main() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    traces = load_hdfs_event_traces(TRACE_PATH)
    trace_lookup = {trace.block_id: trace for trace in traces}
    test_traces = [trace_lookup[block_id] for block_id in split["test_blocks"] if block_id in trace_lookup]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMLogModel(
        vocab_size=len(metadata["token_to_id"]),
        embedding_dim=metadata["embedding_dim"],
        hidden_dim=metadata["hidden_dim"],
        lstm_layers=metadata["lstm_layers"],
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    scores: list[float] = []
    normal_scores: list[float] = []
    anomaly_scores: list[float] = []
    threshold = metadata["threshold"]

    for trace in test_traces:
        score = score_trace_max(
            model=model,
            trace=trace,
            token_to_id=metadata["token_to_id"],
            window_size=metadata["window_size"],
            device=device,
        )
        pred = 1 if score > threshold else 0
        y_true.append(trace.label)
        y_pred.append(pred)
        scores.append(score)
        if trace.label == 1:
            anomaly_scores.append(score)
        else:
            normal_scores.append(score)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    payload = {
        "test_traces": len(test_traces),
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
        "score_summary": {
            "normal_mean": float(np.mean(normal_scores)) if normal_scores else 0.0,
            "anomaly_mean": float(np.mean(anomaly_scores)) if anomaly_scores else 0.0,
            "normal_p95": float(np.percentile(np.array(normal_scores), 95)) if normal_scores else 0.0,
            "anomaly_p95": float(np.percentile(np.array(anomaly_scores), 95)) if anomaly_scores else 0.0,
        },
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
