import csv
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.log_anomaly.hdfs_templates import trace_to_windows
from src.log_anomaly.model import LSTMLogModel


class HDFSTemplateInferenceEngine:
    def __init__(self) -> None:
        self.artifact_dir = Path("data/artifacts")
        self.metadata = json.loads((self.artifact_dir / "hdfs_template_metadata.json").read_text(encoding="utf-8"))
        self.template_map = self._load_template_map()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()
        self.loss_fn = nn.CrossEntropyLoss(reduction="none")

    def _load_model(self) -> LSTMLogModel:
        model = LSTMLogModel(
            vocab_size=len(self.metadata["token_to_id"]),
            embedding_dim=self.metadata["embedding_dim"],
            hidden_dim=self.metadata["hidden_dim"],
            lstm_layers=self.metadata["lstm_layers"],
        ).to(self.device)
        weights_path = self.artifact_dir / "hdfs_template_model.pt"
        model.load_state_dict(torch.load(weights_path, map_location=self.device))
        model.eval()
        return model

    def _load_template_map(self) -> dict[str, str]:
        path = Path(
            r"C:\Users\HP\.cache\kagglehub\datasets\ayenuryrr\loghub-hdfs-hadoop-distributed-file-system-data\versions\3\HDFS_v1\preprocessed\HDFS.log_templates.csv"
        )
        template_map: dict[str, str] = {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                template_map[row["EventId"]] = row["EventTemplate"]
        return template_map

    def _event_text(self, event_id: str) -> str:
        return self.template_map.get(event_id, event_id)

    def analyze_trace(self, block_id: str, events: list[str]) -> dict[str, Any]:
        token_to_id = self.metadata["token_to_id"]
        window_size = self.metadata["window_size"]
        threshold = self.metadata["threshold"]
        trace = type("Trace", (), {"events": events})
        sequences, targets = trace_to_windows(trace, token_to_id, window_size)
        if not sequences:
            raise ValueError(f"Need more than {window_size} events in a trace.")

        window_results = []
        for idx, (seq, target) in enumerate(zip(sequences, targets)):
            features = torch.tensor([seq], dtype=torch.long, device=self.device)
            target_tensor = torch.tensor([target], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.model(features)
                loss = self.loss_fn(logits, target_tensor)
                prob = torch.softmax(logits, dim=-1)[0, target].item()
            input_ids = seq
            input_events = [self.metadata["id_to_token"][str(item)] for item in input_ids]
            target_event = self.metadata["id_to_token"][str(target)]
            window_results.append(
                {
                    "window_index": idx,
                    "input_event_ids": input_events,
                    "input_event_templates": [self._event_text(event) for event in input_events],
                    "expected_next_event_id": target_event,
                    "expected_next_event_template": self._event_text(target_event),
                    "cross_entropy": float(loss.item()),
                    "target_probability": prob,
                }
            )

        score = max(item["cross_entropy"] for item in window_results)
        status = "Anomaly" if score > threshold else "Normal"
        return {
            "block_id": block_id,
            "status": status,
            "score": score,
            "threshold": threshold,
            "window_results": window_results,
        }
