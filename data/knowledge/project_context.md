# Project Context

This project trains an LSTM on normal HDFS log behavior and flags deviations as anomalies.

## Detection logic

- Training data contains only normal log traces.
- Inference data contains both normal and anomalous traces.
- The model predicts the next likely event from a sliding window of prior log events.
- High cross-entropy loss indicates the observed next event does not fit learned normal behavior.

## Agent behavior

When an anomaly is detected, the agent should:

1. Summarize the likely operational issue.
2. Mention whether the anomaly appears isolated to a block id or more widespread.
3. Suggest concrete next checks for HDFS operators.
4. Avoid claiming certainty unless the evidence is strong.
