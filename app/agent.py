import logging
from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage,SystemMessage,HumanMessage,BaseMessage

from app.config import get_settings
from app.llm import get_chat_model
from app.retriever import get_embeddings_filter, get_hybrid_retriever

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
    for i, doc in enumerate(filtered_docs, start=1):
        extra_meta = {k: v for k, v in doc.metadata.items() if k != "source"}
        logger.info(
            "Chunk %d/%d going to LLM | source=%s%s",
            i, len(filtered_docs), doc.metadata.get("source", "unknown"),
            f" | {extra_meta}" if extra_meta else ""
        )

    return {
        "context": "\n\n".join(doc.page_content for doc in filtered_docs),
        "sources": [doc.metadata.get("source", "unknown") for doc in filtered_docs],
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


builder = StateGraph(AgentState)

builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()
