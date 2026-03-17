from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = get_text_splitter()
    split_docs = splitter.split_documents(documents)

    for index, doc in enumerate(split_docs):
        doc.metadata["chunk_id"] = f"chunk-{index}"

    return split_docs
