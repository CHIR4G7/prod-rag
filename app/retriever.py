import hashlib
from collections import defaultdict
from functools import lru_cache
from typing import Any, List

from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app.config import get_settings
from app.vectorstore import get_embeddings, get_vectorstore

settings = get_settings()


class HybridRetriever(BaseRetriever):
    top_k: int = Field(default_factory=lambda: get_settings().retrieval_tok_k)
    fetch_k: int = 25
    bm25_weight: float = 0.5
    vector_weight: float = 0.5
    filter: dict | None = None

    vector_store: Any = None
    vector_retriever: Any = None
    lexical_retriever: Any = None

    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, __context) -> None:
        self.vector_weight = 1 - self.bm25_weight

        search_kwargs = {"k": self.fetch_k}
        if self.filter:
            search_kwargs["filter"] = self.filter

        # Reuse the project's shared Chroma singleton (same collection,
        # persist dir, embedding function, hnsw config) instead of opening
        # a second connection with its own defaults.
        self.vector_store = get_vectorstore()
        self.vector_retriever = self.vector_store.as_retriever(search_kwargs=search_kwargs)
        self.lexical_retriever = self._build_lexical_retriever()

    def _build_lexical_retriever(self):
        stored = (
            self.vector_store.get(where=self.filter, include=["documents", "metadatas"])
            if self.filter
            else self.vector_store.get(include=["documents", "metadatas"])
        )

        if not stored["documents"]:
            return None

        documents = [
            Document(page_content=page_content, metadata=metadata)
            for page_content, metadata in zip(stored["documents"], stored["metadatas"])
        ]
        return BM25Retriever.from_documents(documents, k=self.fetch_k)

    def add_documents(self, documents: list) -> None:
        self.vector_store.add_documents(documents)
        self.lexical_retriever = self._build_lexical_retriever()

    @staticmethod
    def _doc_id(doc: Document) -> str:
        content_hash = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()[:12]
        page_value = doc.metadata.get("page", doc.metadata.get("page_label", ""))
        return f"{doc.metadata.get('source', '')}::{page_value}::{content_hash}"

    @staticmethod
    def _serialize_document(
        doc: Document, rank: int, score: float | None = None
    ) -> dict:
        payload = {
            "rank": rank,
            "content": doc.page_content,
            "metadata": doc.metadata,
        }
        if score is not None:
            payload["score"] = score
        return payload

    def _fuse_rrf(
        self, results_by_retriever: List[tuple], rrf_k: int = 60
    ) -> tuple[list[str], dict[str, float], dict[str, Document], dict[str, dict]]:
        doc_scores = defaultdict(float)
        doc_lookup: dict[str, Document] = {}
        doc_trace: dict[str, dict] = {}

        for retriever_name, results, weight in results_by_retriever:
            for rank, doc in enumerate(results, start=1):
                doc_id = self._doc_id(doc)
                doc_lookup[doc_id] = doc
                doc_scores[doc_id] += weight / (rrf_k + rank)

                if doc_id not in doc_trace:
                    doc_trace[doc_id] = {
                        "doc_id": doc_id,
                        "metadata": doc.metadata,
                        "content": doc.page_content,
                        "vector_rank": None,
                        "bm25_rank": None,
                    }

                doc_trace[doc_id][f"{retriever_name}_rank"] = rank

        ranked_ids = [
            doc_id
            for doc_id, _ in sorted(
                doc_scores.items(), key=lambda x: x[1], reverse=True
            )
        ]
        return ranked_ids, doc_scores, doc_lookup, doc_trace

    def get_retrieval_details(self, query: str, rrf_k: int = 60) -> dict:
        vector_results = self.vector_retriever.invoke(query)
        lexical_results = self.lexical_retriever.invoke(query) if self.lexical_retriever else []

        ranked_ids, doc_scores, _, doc_trace = self._fuse_rrf(
            [
                ("vector", vector_results, self.vector_weight),
                ("bm25", lexical_results, self.bm25_weight),
            ],
            rrf_k=rrf_k,
        )

        return {
            "query": query,
            "weights": {
                "vector": self.vector_weight,
                "bm25": self.bm25_weight,
            },
            "vector_results": [
                self._serialize_document(doc, rank)
                for rank, doc in enumerate(vector_results, start=1)
            ],
            "bm25_results": [
                self._serialize_document(doc, rank)
                for rank, doc in enumerate(lexical_results, start=1)
            ],
            "fused_results": [
                {
                    **doc_trace[doc_id],
                    "fused_score": doc_scores[doc_id],
                }
                for doc_id in ranked_ids[: self.top_k]
            ],
        }

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        vector_results = self.vector_retriever.invoke(
            query, config={"callbacks": run_manager.get_child()}
        )
        lexical_results = self.lexical_retriever.invoke(query) if self.lexical_retriever else []

        ranked_ids, _, doc_lookup, _ = self._fuse_rrf(
            [
                ("vector", vector_results, self.vector_weight),
                ("bm25", lexical_results, self.bm25_weight),
            ],
            rrf_k=60,
        )

        return [doc_lookup[doc_id] for doc_id in ranked_ids[: self.top_k]]


def get_hybrid_retriever(document_sources: list[str] | None = None) -> HybridRetriever:
    # Deliberately NOT cached as a singleton: the BM25/lexical index is built
    # once from whatever's in the vector store at construction time, and
    # app/ingestion.py adds new chunks straight to the shared Chroma store
    # without going through this class's own add_documents(). A cached
    # instance would silently serve a stale BM25 index for anything ingested
    # after it was built. Rebuilding per-call keeps retrieval always correct;
    # revisit this (e.g. cache + explicitly invalidate on ingest) if the
    # collection grows large enough that the rebuild cost matters.
    #
    # document_sources scopes both the vector search and the BM25 index down
    # to just these sources (matched against the "source" metadata set at
    # ingestion time) via HybridRetriever.filter, using Chroma's $in operator
    # for "source is one of these values."
    filter_ = {"source": {"$in": document_sources}} if document_sources else None
    return HybridRetriever(filter=filter_)


@lru_cache
def get_embeddings_filter() -> EmbeddingsFilter:
    # Drops retrieved chunks below a cosine-similarity threshold instead of
    # always keeping exactly top_k regardless of match quality. k=None
    # disables EmbeddingsFilter's own secondary top-k cap, so this is a pure
    # threshold filter, not "keep the best N of whatever passes."
    return EmbeddingsFilter(
        embeddings=get_embeddings(),
        similarity_threshold=settings.embeddings_filter_threshold,
        k=None,
    )
