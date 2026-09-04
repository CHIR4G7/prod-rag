import logging
from pathlib import Path
from typing import TypedDict, Annotated, Optional
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, BaseMessage

from app.config import get_settings
from app.llm import get_chat_model
from app.models import GradeDocument, RewrittenQuery
from app.retriever import get_embeddings_filter, get_hybrid_retriever
from app.security import security_pipeline

settings = get_settings()
logger = logging.getLogger(__name__)

GRADER_V1_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "grader" / "v1.md"
)
QUERY_REWRITE_V1_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "query" / "v1.md"
)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str
    query: str
    context: Optional[str]
    sources: Optional[list[str]]
    documents: Optional[list[str]]
    security_notes: Optional[list[str]]
    evidences: Optional[list[dict]]
    retrieved_docs: Optional[list[Document]]
    needs_rewrite: Optional[bool]


def input_guard(state: AgentState) -> dict:
    is_safe, cleaned, notes = security_pipeline.check_input(state["query"])

    if not is_safe:
        logger.warning("Input blocked by security pipeline: %s", notes)
        return {
            "error": notes[0] if notes else "Input blocked",
            "security_notes": notes,
            "model_used": "blocked",
            "messages": [AIMessage(content="I can't help with that request.")],
        }

    if notes:
        logger.info("Input sanitized by security pipeline: %s", notes)

    return {"query": cleaned, "security_notes": notes}


def route_after_input_guard(state: AgentState) -> str:
    return "blocked" if state.get("error") else "continue"


def retrieve(state: AgentState) -> dict:
    documents = state.get("documents")
    query = state["query"]
    logger.info(
        "Retrieving for query=%r against sources=%s",
        query,
        documents if documents else "all",
    )

    docs = get_hybrid_retriever(document_sources=documents).invoke(query)
    logger.info("Retrieved %d chunks", len(docs))

    filtered_docs = get_embeddings_filter().compress_documents(docs, query)
    logger.info(
        "Retained %d chunk(s) after relevance filtering (threshold=%.2f)",
        len(filtered_docs),
        settings.embeddings_filter_threshold,
    )
    # evidences = []
    # for i, doc in enumerate(filtered_docs, start=1):
    #     extra_meta = {k: v for k, v in doc.metadata.items() if k != "source"}
    #     logger.info(
    #         "Chunk %d/%d going to LLM | source=%s%s",
    #         i, len(filtered_docs), doc.metadata.get("source", "unknown"),
    #         f" | {extra_meta}" if extra_meta else ""
    #     )
    #     evidences.append(
    #         {
    #             "source": doc.metadata.get("source", "unknown"),
    #             "content": doc.page_content,
    #             "metadata": extra_meta,
    #         }
    #     )

    # return {
    #     "context": "\n\n".join(doc.page_content for doc in filtered_docs),
    #     "sources": [doc.metadata.get("source", "unknown") for doc in filtered_docs],
    #     "evidences": evidences,
    # }
    return {"retrieved_docs": filtered_docs}


# Helper Functions for Re-Ranker

def load_grader_v1_prompt(query: str, document_chunk: str) -> str:
    template = GRADER_V1_PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(query=query, document_chunk=document_chunk)


def _to_evidence(doc: Document) -> dict:
    extra_meta = {k: v for k, v in doc.metadata.items() if k != "source"}
    return {
        "source": doc.metadata.get("source", "unknown"),
        "content": doc.page_content,
        "metadata": extra_meta,
    }


def llm_reranking(query: str, docs: list[Document]) -> tuple[list[Document], bool]:
    chat_model = get_chat_model().with_structured_output(GradeDocument)
    reranked_docs: list[Document] = []
    fallback_docs: list[Document] = []

    for idx, doc in enumerate(docs, start=1):
        prompt = load_grader_v1_prompt(query=query, document_chunk=doc.page_content)
        grade = chat_model.invoke(prompt)

        logger.info(
            "Chunk grade %d/%d | relevant=%s | reason=%s",
            idx,
            len(docs),
            grade.is_relevant,
            grade.reason,
        )

        if grade.is_relevant:
            reranked_docs.append(doc)
        fallback_docs.append(doc)

    # If no chunk is relevant, trigger query rewrite
    if not reranked_docs:
        return fallback_docs[:3], True

    return reranked_docs, False


def rerank_documents(state: AgentState):
    retrieved_docs = state.get("retrieved_docs") or []
    needs_rewrite = False

    if not retrieved_docs:
        needs_rewrite = True
        final_docs = []
    elif settings.use_llm_grader:
        final_docs, needs_rewrite = llm_reranking(state["query"], retrieved_docs)
    else:
        final_docs = retrieved_docs

    evidences = [_to_evidence(doc) for doc in final_docs]
    return {
        "retrieved_docs": final_docs,
        "context": "\n\n".join(doc.page_content for doc in final_docs),
        "sources": [doc.metadata.get("source", "unknown") for doc in final_docs],
        "evidences": evidences,
        "needs_rewrite": needs_rewrite,
    }


def generate(state: AgentState) -> dict:
    system_prompt = (
        "You are a helpful assistant answering questions using the provided context. "
        "If the context doesn't contain the answer, say so instead of guessing.\n\n"
        f"Context:\n{state['context']}"
    )
    chat_model = get_chat_model()

    logger.info("Calling LLM model=%s", chat_model.model)
    response = chat_model.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["query"]),
        ]
    )

    return {
        "messages": [AIMessage(content=response.text)],
        "model_used": chat_model.model,
    }


def output_guard(state: AgentState) -> dict:
    last_message = state["messages"][-1]
    validated_text, warnings = security_pipeline.check_output(last_message.content)

    if not warnings:
        return {}

    logger.warning("Output flagged by security pipeline: %s", warnings)
    return {
        "messages": [AIMessage(content=validated_text, id=last_message.id)],
        "security_notes": (state.get("security_notes") or []) + warnings,
    }


# Rewriting the query


def load_query_reranker_v1_prompt(query: str) -> str:
    template = QUERY_REWRITE_V1_PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(query=query)


def rewrite_query(state: AgentState) -> dict:
    query = state["query"]
    retry_count = state.get("retry_count", 0)

    chat_model = get_chat_model().with_structured_output(RewrittenQuery)
    prompt = load_query_reranker_v1_prompt(query=query)
    rewritten_query = chat_model.invoke(prompt)

    new_query = (
        rewritten_query.query if rewritten_query and rewritten_query.query else query
    )
    logger.info("Rewrote query: %r -> %r (retry %d)", query, new_query, retry_count + 1)

    return {
        "retry_count": retry_count + 1,
        "query": new_query,
    }


def route_after_rerank(state: AgentState) -> str:
    if state.get("needs_rewrite") and state.get("retry_count", 0) < settings.max_retry_re_query:
        logger.info(
            "Low document relevance detected. Routing to query rewrite (retry %d/%d)",
            state.get("retry_count", 0) + 1,
            settings.max_retry_re_query,
        )
        return "rewrite"
    return "generate"


builder = StateGraph(AgentState)

builder.add_node("input_guard", input_guard)
builder.add_node("retrieve", retrieve)
builder.add_node("rerank_documents", rerank_documents)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("generate", generate)
builder.add_node("output_guard", output_guard)

builder.add_edge(START, "input_guard")
builder.add_conditional_edges(
    "input_guard",
    route_after_input_guard,
    {"continue": "retrieve", "blocked": END},
)
builder.add_edge("retrieve", "rerank_documents")
builder.add_conditional_edges(
    "rerank_documents",
    route_after_rerank,
    {
        "rewrite": "rewrite_query",
        "generate": "generate",
    },
)
builder.add_edge("rewrite_query", "retrieve")
builder.add_edge("generate", "output_guard")
builder.add_edge("output_guard", END)

graph = builder.compile()
