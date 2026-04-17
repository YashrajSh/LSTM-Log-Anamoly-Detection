from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.log_anomaly.preprocessing import build_event_vocabulary, normalize_event


def read_log_file(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lines_to_events(lines: list[str]) -> list[str]:
    return [normalize_event(line) for line in lines if normalize_event(line)]


def build_sequences(events: list[str], window_size: int) -> tuple[list[list[int]], list[int], dict[str, int], dict[int, str]]:
    vocab = build_event_vocabulary(events)
    event_ids = vocab.encode(events)
    sequences: list[list[int]] = []
    targets: list[int] = []

    for idx in range(len(event_ids) - window_size):
        sequences.append(event_ids[idx : idx + window_size])
        targets.append(event_ids[idx + window_size])

    return sequences, targets, vocab.token_to_id, vocab.id_to_token


@dataclass
class SequenceBundle:
    sequences: list[list[int]]
    targets: list[int]
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]


class LogSequenceDataset(Dataset):
    def __init__(self, sequences: list[list[int]], targets: list[int]) -> None:
        self.sequences = sequences
        self.targets = targets

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.tensor(self.sequences[index], dtype=torch.long)
        target = torch.tensor(self.targets[index], dtype=torch.long)
        return features, target


def build_training_bundle(path: Path, window_size: int) -> SequenceBundle:
    raw_lines = read_log_file(path)
    events = lines_to_events(raw_lines)
    sequences, targets, token_to_id, id_to_token = build_sequences(events, window_size)
    return SequenceBundle(sequences, targets, token_to_id, id_to_token)
