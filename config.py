from __future__ import annotations
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RAG Agent Demo"

    dashscope_api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    chat_model: str = Field(default="qwen3-32b", alias="CHAT_MODEL")
    embedding_model: str = Field(
        default="text-embedding-v1",
        alias="EMBEDDING_MODEL",
    )
    enable_thinking: bool = Field(default=True, alias="ENABLE_THINKING")

    upload_dir: str = str(DATA_DIR / "uploads")
    vector_db_dir: str = str(DATA_DIR / "vectordb")

    chroma_collection_name: str = "rag_demo_collection"
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 4

    max_file_size_mb: int = 20
    supported_extensions: tuple[str, ...] = (".pdf", ".txt", ".md")

    def ensure_directories(self) -> None:
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.vector_db_dir).mkdir(parents=True, exist_ok=True)

    def validate_dashscope_config(self) -> None:
        if not self.dashscope_api_key:
            raise ValueError(
                "缺少 DASHSCOPE_API_KEY，请先在 .env 中配置 DashScope / Tongyi 参数。"
            )

    def validate_embedding_model(self) -> None:
        normalized_name = self.embedding_model.strip().lower()
        if not normalized_name:
            raise ValueError("缺少 EMBEDDING_MODEL，请先在 .env 中配置向量模型。")

        if normalized_name.startswith("qwen") or "rerank" in normalized_name:
            raise ValueError(
                f"当前 EMBEDDING_MODEL={self.embedding_model!r} 看起来不是向量模型。"
                "DashScope 向量化请使用 `text-embedding-v1` 或其他 `text-embedding-*` 模型。"
            )


settings = Settings()
settings.ensure_directories()
