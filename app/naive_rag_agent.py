import logging
from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage,SystemMessage,HumanMessage,BaseMessage

from app.config import get_settings
from app.llm import get_chat_model
from app.retriever import get_embeddings_filter, get_hybrid_retriever
from app.security import security_pipeline
settings = get_settings()
logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
    error:Optional[str]
    retry_count:int
    model_used:str
    query:str
    context:Optional[str]
    sources:Optional[list[str]]
    documents:Optional[list[str]]
    security_notes:Optional[list[str]]
    evidences:Optional[list[dict]]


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
        len(filtered_docs), settings.embeddings_filter_threshold
    )
    evidences = []
    for i, doc in enumerate(filtered_docs, start=1):
        extra_meta = {k: v for k, v in doc.metadata.items() if k != "source"}
        logger.info(
            "Chunk %d/%d going to LLM | source=%s%s",
            i, len(filtered_docs), doc.metadata.get("source", "unknown"),
            f" | {extra_meta}" if extra_meta else ""
        )
        evidences.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "content": doc.page_content,
                "metadata": extra_meta,
            }
        )

    return {
        "context": "\n\n".join(doc.page_content for doc in filtered_docs),
        "sources": [doc.metadata.get("source", "unknown") for doc in filtered_docs],
        "evidences": evidences,
    }


def generate(state: AgentState) -> dict:
    system_prompt = (
        "You are a helpful assistant answering questions using the provided context. "
        "If the context doesn't contain the answer, say so instead of guessing.\n\n"
        f"Context:\n{state['context']}"
    )
    chat_model = get_chat_model()

    logger.info("Calling LLM model=%s", chat_model.model)
    response = chat_model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["query"]),
    ])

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


builder = StateGraph(AgentState)

builder.add_node("input_guard", input_guard)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_node("output_guard", output_guard)

builder.add_edge(START, "input_guard")
builder.add_conditional_edges(
    "input_guard",
    route_after_input_guard,
    {"continue": "retrieve", "blocked": END},
)
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "output_guard")
builder.add_edge("output_guard", END)

graph = builder.compile()