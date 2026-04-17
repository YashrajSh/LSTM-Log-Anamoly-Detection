import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

from src.log_anomaly.hdfs_templates import (
    TemplateSequenceDataset,
    build_template_vocabulary,
    load_hdfs_event_traces,
    split_hdfs_traces,
    trace_to_windows,
)
from src.log_anomaly.model import LSTMLogModel


SOURCE_DIR = Path(
    r"C:\Users\HP\.cache\kagglehub\datasets\ayenuryrr\loghub-hdfs-hadoop-distributed-file-system-data\versions\3\HDFS_v1"
)
TRACE_PATH = SOURCE_DIR / "preprocessed" / "Event_traces.csv"
ARTIFACT_DIR = Path("data/artifacts")
MODEL_PATH = ARTIFACT_DIR / "hdfs_template_model.pt"
METADATA_PATH = ARTIFACT_DIR / "hdfs_template_metadata.json"
SPLIT_PATH = ARTIFACT_DIR / "hdfs_template_split.json"


@dataclass
class TemplateMetadata:
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]
    window_size: int
    embedding_dim: int
    hidden_dim: int
    lstm_layers: int
    threshold: float
    threshold_metric: str
    train_loss_mean: float
    val_accuracy: float


def score_trace_max(
    model: LSTMLogModel,
    trace,
    token_to_id: dict[str, int],
    window_size: int,
    device: torch.device,
) -> float:
    sequences, targets = trace_to_windows(trace, token_to_id, window_size)
    if not sequences:
        return 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="none")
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


def find_best_threshold(scores: list[float], labels: list[int]) -> tuple[float, float]:
    candidates = sorted(set(scores))
    best_threshold = candidates[0] if candidates else 0.0
    best_accuracy = 0.0
    for threshold in candidates:
        preds = [1 if score > threshold else 0 for score in scores]
        accuracy = float(accuracy_score(labels, preds))
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    return best_threshold, best_accuracy


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    traces = load_hdfs_event_traces(TRACE_PATH)
    splits = split_hdfs_traces(
        traces,
        train_normal=50000,
        val_normal=5000,
        val_anomaly=5000,
        test_normal=5000,
        test_anomaly=5000,
        seed=42,
    )
    token_to_id, id_to_token = build_template_vocabulary(splits["train"])

    window_size = 10
    embedding_dim = 32
    hidden_dim = 64
    lstm_layers = 1
    batch_size = 256
    epochs = 8
    learning_rate = 0.001

    dataset = TemplateSequenceDataset(splits["train"], token_to_id, window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LSTMLogModel(
        vocab_size=len(token_to_id),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        lstm_layers=lstm_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history: list[float] = []
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for features, target in loader:
            features = features.to(device)
            target = target.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        history.append(running_loss / max(len(loader), 1))

    train_loss_mean = mean(history)
    val_scores = [
        score_trace_max(model, trace, token_to_id, window_size, device)
        for trace in splits["val"]
    ]
    val_labels = [trace.label for trace in splits["val"]]
    threshold, val_accuracy = find_best_threshold(val_scores, val_labels)

    torch.save(model.state_dict(), MODEL_PATH)
    metadata = TemplateMetadata(
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        window_size=window_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        lstm_layers=lstm_layers,
        threshold=threshold,
        threshold_metric="best validation accuracy on balanced trace split",
        train_loss_mean=train_loss_mean,
        val_accuracy=val_accuracy,
    )
    METADATA_PATH.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")
    SPLIT_PATH.write_text(
        json.dumps(
            {
                "train_blocks": [trace.block_id for trace in splits["train"]],
                "val_blocks": [trace.block_id for trace in splits["val"]],
                "test_blocks": [trace.block_id for trace in splits["test"]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "device": str(device),
                "train_windows": len(dataset),
                "epochs": epochs,
                "final_loss": history[-1],
                "threshold": threshold,
                "val_accuracy": val_accuracy,
                "vocab_size": len(token_to_id),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
