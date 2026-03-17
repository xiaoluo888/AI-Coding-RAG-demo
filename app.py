from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from config import settings
from core.graph import build_rag_graph
from core.loader import load_documents_from_paths
from core.vector_store import ChromaVectorStore
from utils.file_utils import save_uploaded_files


st.set_page_config(
    page_title="RAG Agent Demo",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore()


@st.cache_resource(show_spinner=False)
def get_rag_graph():
    return build_rag_graph(get_vector_store())


def render_sidebar() -> None:
    with st.sidebar:
        st.header("项目说明")
        st.write(
            "这是一个基于 LangChain + LangGraph + Chroma + Streamlit 的本地 RAG 演示项目。"
        )
        st.write("工作流：`retrieve -> generate -> format_output`（当前由 LangGraph 执行）")
        st.write(f"向量库目录：`{settings.vector_db_dir}`")
        st.write(f"上传目录：`{settings.upload_dir}`")


def render_kb_status(vector_store: ChromaVectorStore) -> None:
    stats = vector_store.get_stats()

    col1, col2, col3 = st.columns(3)
    col1.metric("知识库文档数", stats["unique_sources"])
    col2.metric("Chunk 总数", stats["chunk_count"])
    col3.metric("集合名称", settings.chroma_collection_name)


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


def handle_ingestion(vector_store: ChromaVectorStore) -> None:
    st.subheader("1. 文档上传与入库")
    uploaded_files = st.file_uploader(
        "上传 PDF / TXT / MD 文件",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("开始入库", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("请先上传至少一个文档。")
            return

        try:
            saved_paths = save_uploaded_files(uploaded_files, Path(settings.upload_dir))
            documents = load_documents_from_paths(saved_paths)
            added_chunks = vector_store.add_documents(documents)
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)
            return

        st.success(f"入库完成，共新增 {added_chunks} 个文本块。")
        st.cache_resource.clear()
        st.rerun()


def handle_question_answering(vector_store: ChromaVectorStore, rag_graph) -> None:
    st.subheader("2. 知识库问答")

    if vector_store.is_empty():
        st.info("当前知识库为空，请先上传文档并完成入库。")
        return

    question = st.text_input(
        "请输入你的问题",
        placeholder="例如：这个文档的核心结论是什么？",
    )

    if st.button("开始问答", use_container_width=True):
        if not question.strip():
            st.warning("请输入问题后再发起问答。")
            return

        live_reasoning_slot = st.empty()
        live_answer_slot = st.empty()
        collapsed_reasoning_slot = st.empty()

        with live_reasoning_slot.container():
            st.markdown("### 思考过程")
            reasoning_placeholder = st.empty()

        with live_answer_slot.container():
            st.markdown("### 最终回答")
            answer_placeholder = st.empty()

        reasoning_text = ""
        answer_text = ""
        sources: list[dict[str, str]] = []

        try:
            for chunk in rag_graph.stream(
                {"question": question.strip()},
                stream_mode=["messages", "updates"],
                version="v2",
            ):
                if chunk["type"] == "messages":
                    message_chunk, metadata = chunk["data"]
                    if metadata.get("langgraph_node") != "generate":
                        continue

                    reasoning_piece = _content_to_text(
                        message_chunk.additional_kwargs.get("reasoning_content", "")
                    )
                    if reasoning_piece:
                        reasoning_text += reasoning_piece
                        reasoning_placeholder.markdown(reasoning_text + "▌")

                    answer_piece = _content_to_text(message_chunk.content)
                    if answer_piece:
                        answer_text += answer_piece
                        answer_placeholder.markdown(answer_text + "▌")

                elif chunk["type"] == "updates":
                    formatted = chunk["data"].get("format_output", {}).get(
                        "formatted_response", {}
                    )
                    if formatted:
                        answer_text = formatted.get("answer", answer_text)
                        reasoning_text = formatted.get("reasoning", reasoning_text)
                        sources = formatted.get("sources", sources)
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)
            return

        answer_placeholder.markdown(
            answer_text or "知识库中没有检索到相关内容，请尝试换个问法，或先补充文档。"
        )
        live_reasoning_slot.empty()

        with collapsed_reasoning_slot.container():
            with st.expander("查看思考过程", expanded=False):
                st.write(reasoning_text or "本次未返回思考过程。")

        st.markdown("### 来源片段")
        if not sources:
            st.info("本次未返回来源片段。")
            return

        for index, item in enumerate(sources, start=1):
            with st.expander(f"片段 {index} | {item['source']}"):
                st.caption(f"chunk_id: {item['chunk_id']} | file_type: {item['file_type']}")
                st.write(item["content"])


def main() -> None:
    render_sidebar()
    st.title("本地 RAG Agent Demo")
    st.write(
        "上传文档后，系统会自动解析、切分、向量化入库，并通过 LangGraph 组织检索与回答流程。"
    )

    try:
        vector_store = get_vector_store()
        rag_graph = get_rag_graph()
    except Exception as exc:  # noqa: BLE001
        st.error(f"初始化失败：{exc}")
        st.info("请先配置 `.env` 中的 DashScope / Tongyi 参数，然后刷新页面。")
        return

    render_kb_status(vector_store)

    left, right = st.columns([1, 1])
    with left:
        handle_ingestion(vector_store)
    with right:
        handle_question_answering(vector_store, rag_graph)


if __name__ == "__main__":
    main()
