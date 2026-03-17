from __future__ import annotations

from langchain_community.embeddings.dashscope import DashScopeEmbeddings

from config import settings


def get_embeddings() -> DashScopeEmbeddings:
    settings.validate_dashscope_config()
    settings.validate_embedding_model()
    return DashScopeEmbeddings(
        model=settings.embedding_model,
        dashscope_api_key=settings.dashscope_api_key,
    )
