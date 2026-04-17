from src.log_anomaly.dataset import build_sequences
from src.log_anomaly.preprocessing import clean_log_line, tokenize_log_line


def test_clean_log_line_replaces_dynamic_fields() -> None:
    line = "2025-04-17 10:11:12 User login failed from 192.168.1.45 code 500"
    cleaned = clean_log_line(line)
    assert "<timestamp>" in cleaned
    assert "<ip>" in cleaned
    assert "<num>" in cleaned


def test_build_sequences_generates_windows() -> None:
    events = ["a", "b", "c", "d", "e"]
    sequences, targets, _, _ = build_sequences(events, window_size=2)
    assert sequences == [[2, 3], [3, 4], [4, 5]]
    assert targets == [4, 5, 6]


def test_tokenize_log_line_returns_tokens() -> None:
    assert tokenize_log_line("Error connecting to host") == ["error", "connecting", "to", "host"]
