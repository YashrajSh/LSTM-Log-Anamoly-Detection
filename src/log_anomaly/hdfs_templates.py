import ast
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.log_anomaly.preprocessing import PAD_TOKEN, UNK_TOKEN


@dataclass
class TraceRecord:
    block_id: str
    label: int
    events: list[str]


def parse_event_list(value: str) -> list[str]:
    cleaned = value.strip().strip('"')
    if not cleaned:
        return []
    cleaned = cleaned.replace("[", "['").replace("]", "']").replace(",", "','")
    cleaned = cleaned.replace("''", "'")
    return [item.strip().strip("'") for item in ast.literal_eval(cleaned) if item.strip().strip("'")]


def load_hdfs_event_traces(path: Path) -> list[TraceRecord]:
    traces: list[TraceRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            events = parse_event_list(row["Features"])
            if len(events) < 2:
                continue
            label_value = row["Label"].strip().lower()
            label = 0 if label_value == "success" else 1
            traces.append(TraceRecord(block_id=row["BlockId"], label=label, events=events))
    return traces


def build_template_vocabulary(traces: list[TraceRecord]) -> tuple[dict[str, int], dict[int, str]]:
    token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for trace in traces:
        for event in trace.events:
            if event not in token_to_id:
                token_to_id[event] = len(token_to_id)
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    return token_to_id, id_to_token


def split_hdfs_traces(
    traces: list[TraceRecord],
    train_normal: int,
    val_normal: int,
    val_anomaly: int,
    test_normal: int,
    test_anomaly: int,
    seed: int = 42,
) -> dict[str, list[TraceRecord]]:
    rng = random.Random(seed)
    normal_traces = [trace for trace in traces if trace.label == 0]
    anomaly_traces = [trace for trace in traces if trace.label == 1]
    rng.shuffle(normal_traces)
    rng.shuffle(anomaly_traces)

    train = normal_traces[:train_normal]
    val = (
        normal_traces[train_normal : train_normal + val_normal]
        + anomaly_traces[:val_anomaly]
    )
    test = (
        normal_traces[train_normal + val_normal : train_normal + val_normal + test_normal]
        + anomaly_traces[val_anomaly : val_anomaly + test_anomaly]
    )
    rng.shuffle(val)
    rng.shuffle(test)

    return {"train": train, "val": val, "test": test}


def trace_to_windows(
    trace: TraceRecord,
    token_to_id: dict[str, int],
    window_size: int,
) -> tuple[list[list[int]], list[int]]:
    unknown_id = token_to_id.get(UNK_TOKEN, 1)
    event_ids = [token_to_id.get(event, unknown_id) for event in trace.events]
    sequences: list[list[int]] = []
    targets: list[int] = []
    for idx in range(len(event_ids) - window_size):
        sequences.append(event_ids[idx : idx + window_size])
        targets.append(event_ids[idx + window_size])
    return sequences, targets


class TemplateSequenceDataset(Dataset):
    def __init__(self, traces: list[TraceRecord], token_to_id: dict[str, int], window_size: int) -> None:
        self.sequences: list[list[int]] = []
        self.targets: list[int] = []
        for trace in traces:
            seqs, tgts = trace_to_windows(trace, token_to_id, window_size)
            self.sequences.extend(seqs)
            self.targets.extend(tgts)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.sequences[index], dtype=torch.long),
            torch.tensor(self.targets[index], dtype=torch.long),
        )
