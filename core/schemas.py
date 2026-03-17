from __future__ import annotations

from typing import Any, Literal, TypedDict

from langchain_core.documents import Document


class FormattedResponse(TypedDict, total=False):
    answer: str
    reasoning: str
    sources: list[dict[str, Any]]


class StreamEvent(TypedDict):
    type: Literal["reasoning", "answer"]
    text: str


class GraphState(TypedDict, total=False):
    question: str
    retrieved_docs: list[Document]
    answer: str
    reasoning: str
    formatted_response: FormattedResponse
