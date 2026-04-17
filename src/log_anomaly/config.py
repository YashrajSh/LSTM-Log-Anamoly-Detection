from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = Field(default="LSTM Log Anomaly Detection", alias="APP_NAME")
    app_env: str = Field(default="dev", alias="APP_ENV")
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    ui_port: int = Field(default=8501, alias="UI_PORT")

    model_dir: Path = Field(default=Path("data/artifacts"), alias="MODEL_DIR")
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    rag_dir: Path = Field(default=Path("data/knowledge"), alias="RAG_DIR")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.1", alias="OLLAMA_MODEL")
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")

    top_k_rag: int = Field(default=4, alias="TOP_K_RAG")
    window_size: int = Field(default=5, alias="WINDOW_SIZE")
    embedding_dim: int = Field(default=128, alias="EMBEDDING_DIM")
    hidden_dim: int = Field(default=128, alias="HIDDEN_DIM")
    lstm_layers: int = Field(default=1, alias="LSTM_LAYERS")
    batch_size: int = Field(default=64, alias="BATCH_SIZE")
    epochs: int = Field(default=5, alias="EPOCHS")
    learning_rate: float = Field(default=0.001, alias="LEARNING_RATE")
    anomaly_threshold: float = Field(default=3.5, alias="ANOMALY_THRESHOLD")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def train_log_path(self) -> Path:
        return self.data_dir / "raw" / "train_normal.log"

    @property
    def test_log_path(self) -> Path:
        return self.data_dir / "raw" / "test_mixed.log"

    @property
    def metadata_path(self) -> Path:
        return self.model_dir / "metadata.json"

    @property
    def weights_path(self) -> Path:
        return self.model_dir / "model.pt"

    @property
    def faiss_index_path(self) -> Path:
        return self.model_dir / "knowledge.index"

    @property
    def knowledge_manifest_path(self) -> Path:
        return self.model_dir / "knowledge_manifest.json"

    @property
    def tfidf_vectorizer_path(self) -> Path:
        return self.model_dir / "knowledge_vectorizer.pkl"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "raw").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "processed").mkdir(parents=True, exist_ok=True)
    settings.rag_dir.mkdir(parents=True, exist_ok=True)
    return settings
