from __future__ import annotations
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import settings
from core.embeddings import get_embeddings
from core.splitter import split_documents


class ChromaVectorStore:
    def __init__(self) -> None:
        Path(settings.vector_db_dir).mkdir(parents=True, exist_ok=True)
        self.vector_store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=get_embeddings(),
            persist_directory=settings.vector_db_dir,
        )

    def add_documents(self, documents: list[Document]) -> int:
        split_docs = split_documents(documents)
        if not split_docs:
            raise ValueError("文档切分后为空，无法完成入库。")

        ids = [
            f"{doc.metadata.get('source', 'unknown')}-{doc.metadata.get('chunk_id', idx)}"
            for idx, doc in enumerate(split_docs)
        ]
        try:
            self.vector_store.add_documents(documents=split_docs, ids=ids)
        except Exception as exc:  # noqa: BLE001
            error_message = str(exc)
            if "url error" in error_message.lower() or "invalidparameter" in error_message.lower():
                raise ValueError(
                    "DashScope 向量化失败。请优先检查 `.env` 里的 `EMBEDDING_MODEL` 是否为"
                    " `text-embedding-*` 模型；如果你之前走过 OpenAI-compatible 方案，"
                    " 也请删除遗留的 `BASE_URL` 配置后再重试。"
                ) from exc
            raise
        return len(split_docs)

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        top_k = k or settings.retrieval_top_k
        return self.vector_store.similarity_search(query=query, k=top_k)

    def get_stats(self) -> dict[str, int]:
        payload = self.vector_store.get()
        metadatas = payload.get("metadatas", [])
        sources = {
            metadata.get("source")
            for metadata in metadatas
            if isinstance(metadata, dict) and metadata.get("source")
        }
        return {
            "chunk_count": len(metadatas),
            "unique_sources": len(sources),
        }

    def is_empty(self) -> bool:
        return self.get_stats()["chunk_count"] == 0
