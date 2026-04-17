import json

import torch
from torch import nn

from src.log_anomaly.config import Settings
from src.log_anomaly.dataset import lines_to_events
from src.log_anomaly.model import LSTMLogModel


class InferenceEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata = self._load_metadata()
        self.model = self._load_model()
        self.loss_fn = nn.CrossEntropyLoss(reduction="none")

    def _load_metadata(self) -> dict:
        if not self.settings.metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata missing at {self.settings.metadata_path}. Run training first."
            )
        return json.loads(self.settings.metadata_path.read_text(encoding="utf-8"))

    def _load_model(self) -> LSTMLogModel:
        token_to_id = self.metadata["token_to_id"]
        model = LSTMLogModel(
            vocab_size=len(token_to_id),
            embedding_dim=self.metadata["embedding_dim"],
            hidden_dim=self.metadata["hidden_dim"],
            lstm_layers=self.metadata["lstm_layers"],
        ).to(self.device)
        if not self.settings.weights_path.exists():
            raise FileNotFoundError(f"Model weights missing at {self.settings.weights_path}.")
        state_dict = torch.load(self.settings.weights_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def analyze_logs(self, lines: list[str]) -> dict:
        events = lines_to_events(lines)
        window_size = self.metadata["window_size"]
        token_to_id = self.metadata["token_to_id"]
        unknown_id = token_to_id.get("<UNK>", 1)

        if len(events) <= window_size:
            raise ValueError(f"Need more than {window_size} events to analyze a sequence.")

        event_ids = [token_to_id.get(event, unknown_id) for event in events]
        window_results = []

        for idx in range(len(event_ids) - window_size):
            seq = event_ids[idx : idx + window_size]
            target = event_ids[idx + window_size]
            features = torch.tensor([seq], dtype=torch.long, device=self.device)
            target_tensor = torch.tensor([target], dtype=torch.long, device=self.device)

            with torch.no_grad():
                logits = self.model(features)
                loss = self.loss_fn(logits, target_tensor)
                prob = torch.softmax(logits, dim=-1)[0, target].item()

            window_results.append(
                {
                    "window_index": idx,
                    "input_window_events": events[idx : idx + window_size],
                    "cross_entropy": float(loss.item()),
                    "target_probability": prob,
                    "expected_next_event": events[idx + window_size],
                }
            )

        max_score = max(item["cross_entropy"] for item in window_results)
        threshold = self.metadata.get("anomaly_threshold", self.settings.anomaly_threshold)
        status = "Anomaly" if max_score > threshold else "Normal"

        return {
            "status": status,
            "score": max_score,
            "threshold": threshold,
            "window_results": window_results,
        }
