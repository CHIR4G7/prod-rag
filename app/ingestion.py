import io
import logging

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation
from pypdf import PdfReader

from app.config import get_settings
from app.storage import download_from_s3
from app.vectorstore import get_vectorstore

settings = get_settings()
logger = logging.getLogger(__name__)


def load_document(content: bytes, filename: str) -> list[Document]:
    lower = filename.lower()

    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": filename, "page": i},
            )
            for i, page in enumerate(reader.pages)
        ]

    if lower.endswith(".txt") or lower.endswith(".md"):
        return [Document(page_content=content.decode("utf-8"), metadata={"source": filename})]

    if lower.endswith(".docx"):
        # Word has no structural "page" concept exposed via python-docx
        # (pagination is a rendering-time detail), so this is treated as one
        # Document, same as .txt/.md - the text splitter chunks it after.
        doc = DocxDocument(io.BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [Document(page_content=text, metadata={"source": filename})]

    if lower.endswith(".pptx"):
        # Slides ARE a natural structural boundary, so one Document per
        # slide, mirroring the PDF per-page pattern above.
        prs = Presentation(io.BytesIO(content))
        return [
            Document(
                page_content="\n".join(
                    shape.text_frame.text
                    for shape in slide.shapes
                    if shape.has_text_frame and shape.text_frame.text.strip()
                ),
                metadata={"source": filename, "slide": i},
            )
            for i, slide in enumerate(prs.slides)
        ]

    raise ValueError(f"Unsupported file type: {filename}")


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def add_documents_in_batches(chunks: list[Document], batch_size: int, key: str) -> None:
    vectorstore = get_vectorstore()
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        vectorstore.add_documents(batch)
        logger.info(
            "Stored chunks %d-%d of %d for %s",
            start + 1, min(start + batch_size, total), total, key
        )


def ingest_s3_object(bucket: str, key: str) -> dict:
    content = download_from_s3(bucket, key)

    docs = load_document(content, filename=key)
    logger.info("Loaded %d document(s) from %s", len(docs), key)

    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    logger.info("Split into %d chunk(s) for %s", len(chunks), key)

    add_documents_in_batches(chunks, settings.ingestion_batch_size, key)

    return {"chunks_created": len(chunks), "source": key}
