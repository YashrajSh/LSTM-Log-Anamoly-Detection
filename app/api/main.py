from fastapi import FastAPI, HTTPException

from src.log_anomaly.agentic import AgenticReasoner
from src.log_anomaly.config import get_settings
from src.log_anomaly.hdfs_template_inference import HDFSTemplateInferenceEngine
from src.log_anomaly.inference import InferenceEngine
from src.log_anomaly.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HDFSAnalyzeRequest,
    HDFSAnalyzeResponse,
    HealthResponse,
    TrainResponse,
)
from src.log_anomaly.training import Trainer

settings = get_settings()
app = FastAPI(title=settings.app_name)


@app.get("/health", response_model=HealthResponse)
def healthcheck() -> HealthResponse:
    return HealthResponse(status="ok", environment=settings.app_env)


@app.post("/train", response_model=TrainResponse)
def train_model() -> TrainResponse:
    trainer = Trainer(settings)
    report = trainer.train_from_default_files()
    return TrainResponse(**report)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_logs(payload: AnalyzeRequest) -> AnalyzeResponse:
    engine = InferenceEngine(settings)

    if not payload.logs:
        raise HTTPException(status_code=400, detail="At least one log line is required.")

    result = engine.analyze_logs(payload.logs)
    reasoning = None

    if payload.enable_agent and result["status"] == "Anomaly":
        agent = AgenticReasoner(settings)
        ranked_windows = sorted(
            result["window_results"],
            key=lambda item: item["cross_entropy"],
            reverse=True,
        )[:3]
        agent_logs: list[str] = []
        for window in ranked_windows:
            agent_logs.extend(window.get("input_window_events", []))
            agent_logs.append(window["expected_next_event"])
        reasoning = agent.explain_anomaly(
            logs=agent_logs,
            anomaly_score=result["score"],
            top_references=payload.top_references,
        )

    return AnalyzeResponse(
        status=result["status"],
        score=result["score"],
        threshold=result["threshold"],
        window_results=result["window_results"],
        reasoning=reasoning,
    )


@app.post("/analyze-hdfs-template", response_model=HDFSAnalyzeResponse)
def analyze_hdfs_template(payload: HDFSAnalyzeRequest) -> HDFSAnalyzeResponse:
    engine = HDFSTemplateInferenceEngine()
    result = engine.analyze_trace(payload.block_id, payload.events)
    reasoning = None

    if payload.enable_agent and result["status"] == "Anomaly":
        agent = AgenticReasoner(settings)
        ranked_windows = sorted(
            result["window_results"],
            key=lambda item: item["cross_entropy"],
            reverse=True,
        )[:3]
        agent_logs: list[str] = []
        for window in ranked_windows:
            agent_logs.extend(window["input_event_templates"])
            agent_logs.append(window["expected_next_event_template"])
        reasoning = agent.explain_anomaly(
            logs=agent_logs,
            anomaly_score=result["score"],
            top_references=payload.top_references,
        )

    return HDFSAnalyzeResponse(
        block_id=result["block_id"],
        status=result["status"],
        score=result["score"],
        threshold=result["threshold"],
        window_results=result["window_results"],
        reasoning=reasoning,
    )
