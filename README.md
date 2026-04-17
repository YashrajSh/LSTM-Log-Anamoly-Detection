# LSTM Log Anomaly Detection with Agentic AI

This project implements a semi-supervised log anomaly detection pipeline inspired by DeepLog-style sequence modeling and the report you shared:

1. Learn what "normal" system behavior looks like from normal logs only.
2. Use an LSTM to predict the next event in a log sequence.
3. Score deviations as anomalies at inference time.
4. Route anomalous sequences into an agentic reasoning layer for root-cause analysis and suggested remediation.

## What is already built

- A preprocessing pipeline for raw logs
- Sliding-window sequence generation
- A PyTorch LSTM next-event predictor
- Training and inference utilities
- A FastAPI backend with `/health`, `/train`, and `/analyze`
- A Streamlit dashboard for file upload and anomaly inspection
- An agentic reasoning module with:
  - retrieval over local docs/log notes
  - optional OpenAI or Ollama support
  - structured incident summary output

## Project layout

```text
.
|-- app
|   |-- api
|   |   `-- main.py
|   `-- ui
|       `-- streamlit_app.py
|-- data
|   |-- artifacts
|   |-- processed
|   |-- raw
|   `-- knowledge
|-- scripts
|   |-- ingest_knowledge.py
|   `-- train_model.py
|-- src
|   `-- log_anomaly
|       |-- agentic.py
|       |-- config.py
|       |-- dataset.py
|       |-- inference.py
|       |-- model.py
|       |-- preprocessing.py
|       |-- rag.py
|       |-- schemas.py
|       `-- training.py
`-- tests
```

## Quick start

### 1. Create environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

### 2. Add data

Put your raw logs in:

- `data/raw/train_normal.log` for normal-only training logs
- `data/raw/test_mixed.log` for mixed normal/anomalous inference logs

Expected format: one log event per line.

If you downloaded the LogHub `HDFS_v1` dataset, you can generate these files automatically:

```powershell
python scripts/prepare_hdfs_dataset.py --source-dir "C:\path\to\HDFS_v1"
```

### 3. Optional: add knowledge docs for the AI agent

Place PDFs, markdown, or text files inside `data/knowledge/`.

Then index them:

```powershell
python scripts/ingest_knowledge.py
```

### 4. Train

```powershell
python scripts/train_model.py
```

For HDFS specifically, a stronger option is the template-based pipeline:

```powershell
python scripts/train_hdfs_templates.py
python scripts/evaluate_hdfs_templates.py
```

### 5. Run backend

```powershell
uvicorn app.api.main:app --reload
```

### 6. Run UI

```powershell
streamlit run app/ui/streamlit_app.py
```

## Where your role is needed

You only need to step in for the parts that require project-specific assets or choices:

1. Dataset selection and placement
   - I built the code to work with line-based log files.
   - You need to provide the actual HDFS or target-system logs in `data/raw/`.

2. Knowledge base for the agent
   - If you want the agent to explain anomalies using your system docs, upload PDFs/markdown files to `data/knowledge/`.

3. LLM provider credentials
   - For OpenAI: add `OPENAI_API_KEY` in `.env`
   - For Ollama: ensure a local model is running and set the provider/model values in `.env`

4. Threshold calibration
   - After first training run, we should tune the anomaly threshold using your real validation data.

## Recommended build sequence

1. Start with HDFS and confirm the full training/inference loop works.
2. Add your own logs once the baseline is stable.
3. Add docs and historical incident notes for RAG.
4. Turn on the agentic reasoning layer.
5. Tune thresholds and prompting based on observed incidents.

## Notes

- GPU is helpful but not required for the scaffold.
- The agentic layer is designed to degrade gracefully if no LLM credentials are configured.
- The retrieval module uses sentence embeddings plus FAISS for local semantic search.
