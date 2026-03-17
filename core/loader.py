from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from config import settings
from utils.text_utils import clean_text


def _load_single_file(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix in {".txt", ".md"}:
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError(f"暂不支持的文件类型: {file_path.name}")

    return loader.load()


def load_documents_from_paths(file_paths: list[Path]) -> list[Document]:
    documents: list[Document] = []

    for file_path in file_paths:
        if file_path.suffix.lower() not in settings.supported_extensions:
            raise ValueError(f"文件类型不支持: {file_path.name}")

        loaded_docs = _load_single_file(file_path)
        for index, doc in enumerate(loaded_docs):
            cleaned_content = clean_text(doc.page_content)
            if not cleaned_content:
                continue

            metadata = dict(doc.metadata)
            metadata.update(
                {
                    "source": file_path.name,
                    "file_type": file_path.suffix.lower().lstrip("."),
                    "page": metadata.get("page", index),
                }
            )
            documents.append(Document(page_content=cleaned_content, metadata=metadata))

    if not documents:
        raise ValueError("未解析到有效文档内容，请检查文件是否为空或格式是否正确。")

    return documents
