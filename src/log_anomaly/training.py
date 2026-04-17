import json
from statistics import mean, pstdev
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.log_anomaly.config import Settings
from src.log_anomaly.dataset import LogSequenceDataset, build_training_bundle
from src.log_anomaly.model import LSTMLogModel


@dataclass
class TrainingMetadata:
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]
    window_size: int
    embedding_dim: int
    hidden_dim: int
    lstm_layers: int
    anomaly_threshold: float
    train_loss_mean: float
    train_loss_std: float


class Trainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train_from_default_files(self) -> dict:
        bundle = build_training_bundle(self.settings.train_log_path, self.settings.window_size)
        if not bundle.sequences:
            raise ValueError("Not enough training events to create at least one sliding window.")

        dataset = LogSequenceDataset(bundle.sequences, bundle.targets)
        loader = DataLoader(dataset, batch_size=self.settings.batch_size, shuffle=True)

        model = LSTMLogModel(
            vocab_size=len(bundle.token_to_id),
            embedding_dim=self.settings.embedding_dim,
            hidden_dim=self.settings.hidden_dim,
            lstm_layers=self.settings.lstm_layers,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.settings.learning_rate)
        criterion = nn.CrossEntropyLoss()

        model.train()
        loss_history: list[float] = []
        for _ in range(self.settings.epochs):
            epoch_loss = 0.0
            for features, target in loader:
                features = features.to(self.device)
                target = target.to(self.device)
                optimizer.zero_grad()
                logits = model(features)
                loss = criterion(logits, target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            loss_history.append(epoch_loss / max(len(loader), 1))

        model.eval()
        per_window_losses: list[float] = []
        with torch.no_grad():
            for features, target in DataLoader(dataset, batch_size=self.settings.batch_size, shuffle=False):
                features = features.to(self.device)
                target = target.to(self.device)
                logits = model(features)
                window_losses = nn.CrossEntropyLoss(reduction="none")(logits, target)
                per_window_losses.extend(window_losses.detach().cpu().tolist())

        loss_mean = mean(per_window_losses)
        loss_std = pstdev(per_window_losses) if len(per_window_losses) > 1 else 0.0
        calibrated_threshold = loss_mean + (2.0 * loss_std)

        torch.save(model.state_dict(), self.settings.weights_path)
        metadata = TrainingMetadata(
            token_to_id=bundle.token_to_id,
            id_to_token=bundle.id_to_token,
            window_size=self.settings.window_size,
            embedding_dim=self.settings.embedding_dim,
            hidden_dim=self.settings.hidden_dim,
            lstm_layers=self.settings.lstm_layers,
            anomaly_threshold=calibrated_threshold,
            train_loss_mean=loss_mean,
            train_loss_std=loss_std,
        )
        self.settings.metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")

        return {
            "message": "Training completed",
            "device": str(self.device),
            "epochs": self.settings.epochs,
            "samples": len(dataset),
            "final_loss": loss_history[-1],
            "calibrated_threshold": calibrated_threshold,
            "weights_path": str(self.settings.weights_path),
        }
