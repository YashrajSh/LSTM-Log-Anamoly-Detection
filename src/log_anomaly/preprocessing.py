import re
from collections import Counter
from dataclasses import dataclass


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

IP_REGEX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
HEX_REGEX = re.compile(r"\b0x[a-fA-F0-9]+\b")
TIMESTAMP_REGEX = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:,\d+|.\d+|Z)?\b")
NUMBER_REGEX = re.compile(r"\b\d+\b")
MULTISPACE_REGEX = re.compile(r"\s+")


def clean_log_line(line: str) -> str:
    text = line.lower().strip()
    text = TIMESTAMP_REGEX.sub(" <timestamp> ", text)
    text = IP_REGEX.sub(" <ip> ", text)
    text = HEX_REGEX.sub(" <hex> ", text)
    text = NUMBER_REGEX.sub(" <num> ", text)
    text = MULTISPACE_REGEX.sub(" ", text)
    return text.strip()


def tokenize_log_line(line: str) -> list[str]:
    cleaned = clean_log_line(line)
    return cleaned.split() if cleaned else []


def normalize_event(line: str) -> str:
    return " ".join(tokenize_log_line(line))


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    @classmethod
    def build(cls, tokens: list[str], min_freq: int = 1) -> "Vocabulary":
        counts = Counter(tokens)
        token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token, freq in counts.items():
            if freq >= min_freq and token not in token_to_id:
                token_to_id[token] = len(token_to_id)
        id_to_token = {idx: token for token, idx in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_id.get(token, self.token_to_id[UNK_TOKEN]) for token in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_token.get(idx, UNK_TOKEN) for idx in ids]


def build_event_vocabulary(events: list[str], min_freq: int = 1) -> Vocabulary:
    return Vocabulary.build(events, min_freq=min_freq)
