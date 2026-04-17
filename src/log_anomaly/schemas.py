from typing import Any

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    logs: list[str] = Field(default_factory=list)
    enable_agent: bool = True
    top_references: int = 4


class HDFSAnalyzeRequest(BaseModel):
    block_id: str
    events: list[str] = Field(default_factory=list)
    enable_agent: bool = True
    top_references: int = 4


class AnalyzeResponse(BaseModel):
    status: str
    score: float
    threshold: float
    window_results: list[dict[str, Any]]
    reasoning: dict[str, Any] | None = None


class HDFSAnalyzeResponse(BaseModel):
    block_id: str
    status: str
    score: float
    threshold: float
    window_results: list[dict[str, Any]]
    reasoning: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    environment: str


class TrainResponse(BaseModel):
    message: str
    device: str
    epochs: int
    samples: int
    final_loss: float
    calibrated_threshold: float
    weights_path: str
