from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessageChunk
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi

from config import settings
from core.schemas import StreamEvent


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "你是一个严谨的知识库问答助手。请严格依据提供的上下文回答问题。"
                "如果上下文不足以回答，请明确说明“知识库中没有足够信息支持回答该问题”。"
                "回答尽量简洁、清晰，并优先使用中文。"
            ),
        ),
        (
            "human",
            "问题：{question}\n\n可用上下文：\n{context}",
        ),
    ]
)


def get_chat_model() -> ChatTongyi:
    settings.validate_dashscope_config()
    return ChatTongyi(
        model=settings.chat_model,
        dashscope_api_key=settings.dashscope_api_key,
        temperature=0,
        model_kwargs={"enable_thinking": settings.enable_thinking},
    )


def format_docs_as_context(documents: list[Document]) -> str:
    if not documents:
        return "无可用上下文。"

    formatted_chunks: list[str] = []
    for doc in documents:
        formatted_chunks.append(
            "\n".join(
                [
                    f"来源文件：{doc.metadata.get('source', 'unknown')}",
                    f"Chunk ID：{doc.metadata.get('chunk_id', 'unknown')}",
                    f"内容：{doc.page_content}",
                ]
            )
        )
    return "\n\n".join(formatted_chunks)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
        return "".join(text_parts)

    return str(content or "")


def _chunk_to_answer_text(chunk: BaseMessageChunk) -> str:
    return _content_to_text(chunk.content)


def _chunk_to_reasoning_text(chunk: BaseMessageChunk) -> str:
    return _content_to_text(chunk.additional_kwargs.get("reasoning_content", ""))


def stream_answer_events(question: str, documents: list[Document]) -> Iterator[StreamEvent]:
    if not documents:
        yield {
            "type": "answer",
            "text": "知识库中没有检索到相关内容，请尝试换个问法，或先补充文档。",
        }
        return

    model = get_chat_model()
    chain = RAG_PROMPT | model

    for chunk in chain.stream(
        {
            "question": question,
            "context": format_docs_as_context(documents),
        }
    ):
        reasoning_text = _chunk_to_reasoning_text(chunk)
        if reasoning_text:
            yield {"type": "reasoning", "text": reasoning_text}

        answer_text = _chunk_to_answer_text(chunk)
        if answer_text:
            yield {"type": "answer", "text": answer_text}


def generate_answer_with_reasoning(question: str, documents: list[Document]) -> tuple[str, str]:
    reasoning_parts: list[str] = []
    answer_parts: list[str] = []

    for event in stream_answer_events(question=question, documents=documents):
        if event["type"] == "reasoning":
            reasoning_parts.append(event["text"])
        elif event["type"] == "answer":
            answer_parts.append(event["text"])

    return "".join(answer_parts), "".join(reasoning_parts)


def generate_answer(question: str, documents: list[Document]) -> str:
    answer, _ = generate_answer_with_reasoning(question=question, documents=documents)
    return answer
