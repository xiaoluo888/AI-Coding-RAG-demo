from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from core.rag_chain import generate_answer_with_reasoning
from core.schemas import GraphState
from core.vector_store import ChromaVectorStore


def retrieve_documents(question: str, vector_store: ChromaVectorStore):
    return vector_store.similarity_search(query=question)


def format_sources(docs) -> list[dict[str, str]]:
    return [
        {
            "source": doc.metadata.get("source", "unknown"),
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "file_type": doc.metadata.get("file_type", "unknown"),
            "content": doc.page_content,
        }
        for doc in docs
    ]


def build_rag_graph(vector_store: ChromaVectorStore):
    def retrieve(state: GraphState) -> GraphState:
        question = state["question"]
        docs = retrieve_documents(question=question, vector_store=vector_store)
        return {"question": question, "retrieved_docs": docs}

    def generate(state: GraphState) -> GraphState:
        question = state["question"]
        docs = state.get("retrieved_docs", [])
        answer, reasoning = generate_answer_with_reasoning(
            question=question, documents=docs
        )
        return {
            "question": question,
            "retrieved_docs": docs,
            "answer": answer,
            "reasoning": reasoning,
        }

    def format_output(state: GraphState) -> GraphState:
        docs = state.get("retrieved_docs", [])
        formatted_sources = format_sources(docs)

        return {
            "question": state["question"],
            "retrieved_docs": docs,
            "answer": state["answer"],
            "reasoning": state.get("reasoning", ""),
            "formatted_response": {
                "answer": state["answer"],
                "reasoning": state.get("reasoning", ""),
                "sources": formatted_sources,
            },
        }

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("format_output", format_output)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "format_output")
    graph.add_edge("format_output", END)

    return graph.compile()
