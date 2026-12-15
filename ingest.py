"""Loads the documents, chunks them with LlamaIndex and indexes them in Pinecone."""

import hashlib
from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import HTMLTagReader

import config
import knowledge_base
from skills.image_transcription import ImageTranscriptionReader

READERS = {
    ".html": HTMLTagReader(tag="body"),
    **dict.fromkeys(config.IMAGE_MEDIA_TYPES, ImageTranscriptionReader()),
}
SUPPORTED_SUFFIXES = {".pdf", *READERS}  # PDFs use LlamaIndex's built-in PDF reader


def _find_documents() -> list[Path]:
    unique_files: dict[str, Path] = {}
    # Shortest name first, so "X.pdf" is kept over a byte-identical "X copy.pdf".
    for path in sorted(
        config.DOCUMENTS_DIR.rglob("*"), key=lambda path: (len(path.name), path)
    ):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            unique_files.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    return sorted(unique_files.values())


def _keep_source_metadata(document: Document) -> None:
    file_path = Path(document.metadata["file_path"]).relative_to(config.DOCUMENTS_DIR)
    page = document.metadata.get("page_label")
    document.metadata = {"file_path": file_path.as_posix()}
    if page:
        document.metadata["page_label"] = page


def run() -> None:
    files = _find_documents()
    if not files:
        raise SystemExit(f"No documents found in {config.DOCUMENTS_DIR}.")
    reader = SimpleDirectoryReader(
        input_files=files, file_extractor=READERS, raise_on_error=True
    )
    documents = reader.load_data(show_progress=True)
    for document in documents:
        _keep_source_metadata(document)
    splitter = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    nodes = splitter.get_nodes_from_documents(documents)
    knowledge_base.rebuild(nodes)
    print(f"Indexed {len(nodes)} chunks from {len(files)} files in Pinecone.")
