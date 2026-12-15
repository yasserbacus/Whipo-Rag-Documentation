"""Indexes new and edited documents with LlamaIndex, and drops deleted ones."""

import hashlib
import logging
from collections import defaultdict
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.readers.file import HTMLTagReader

import config
import knowledge_base

# llama-index-readers-file calls logging.basicConfig(level=INFO) on import,
# which would print every HTTP request; keep the console to warnings.
logging.getLogger().setLevel(logging.WARNING)

READERS = {".html": HTMLTagReader(tag="body")}
SUPPORTED_SUFFIXES = {".pdf", *READERS}  # PDFs use LlamaIndex's built-in PDF reader
# Part of every file fingerprint, so changing how chunks are made or embedded
# re-indexes every file.
INDEX_SETTINGS = "|".join(
    map(
        str,
        (
            config.CHUNK_SIZE,
            config.CHUNK_OVERLAP,
            config.DENSE_MODEL,
            config.SPARSE_MODEL,
        ),
    )
)


def run() -> str:
    files = _find_documents()
    if not files:
        return f"No PDF or HTML documents found in {config.DOCUMENTS_DIR}."
    stored = _stored_chunks()
    changed = {
        fingerprint: path
        for fingerprint, path in files.items()
        if not _is_complete(stored.get(fingerprint, []))
    }
    removed = [fingerprint for fingerprint in stored if fingerprint not in files]
    nodes = _chunk(changed) if changed else []
    knowledge_base.add(nodes)
    # Old chunks are deleted only after the new ones are stored, so a failed
    # ingest never leaves chat without the documents.
    knowledge_base.delete([chunk for old in removed for chunk in stored[old]])
    return (
        f"Indexed {len(changed)} new or edited files ({len(nodes)} chunks), "
        f"removed {len(removed)} old versions or deleted files, "
        f"skipped {len(files) - len(changed)} unchanged files."
    )


def save_upload(file_name: str, content: bytes) -> bool:
    # Only the bare file name is kept, so an upload can't be written outside the folder.
    name = Path(file_name).name
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        return False
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (config.UPLOADS_DIR / name).write_bytes(content)
    return True


def _find_documents() -> dict[str, Path]:
    files: dict[str, Path] = {}
    seen_contents: set[str] = set()
    # Shortest name first, so "X.pdf" is kept over a byte-identical "X copy.pdf".
    for path in sorted(
        config.DOCUMENTS_DIR.rglob("*"), key=lambda path: (len(path.name), path)
    ):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if content_hash in seen_contents:
            continue
        seen_contents.add(content_hash)
        identity = f"{INDEX_SETTINGS}|{_relative_path(path)}|{content_hash}"
        files[hashlib.sha256(identity.encode()).hexdigest()] = path
    return files


def _chunk(files: dict[str, Path]) -> list[BaseNode]:
    fingerprints = {
        _relative_path(path): fingerprint for fingerprint, path in files.items()
    }
    reader = SimpleDirectoryReader(
        input_files=list(files.values()), file_extractor=READERS, raise_on_error=True
    )
    documents = reader.load_data(show_progress=True)
    for document in documents:
        file_path = _relative_path(Path(document.metadata["file_path"]))
        page = document.metadata.get("page_label")
        document.metadata = {"file_path": file_path}
        if page:
            document.metadata["page_label"] = page
        document.id_ = fingerprints[file_path]
    splitter = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    nodes = splitter.get_nodes_from_documents(documents)
    chunks_by_file: defaultdict[str, list[BaseNode]] = defaultdict(list)
    for node in nodes:
        chunks_by_file[node.ref_doc_id].append(node)
    for fingerprint, chunks in chunks_by_file.items():
        for number, chunk in enumerate(chunks, 1):
            # Pinecone stores this as "<fingerprint>#<id>", so each record names the
            # file version it came from and how many chunks that version has.
            chunk.id_ = f"{fingerprint}-{number}-of-{len(chunks)}"
    return nodes


def _stored_chunks() -> dict[str, list[str]]:
    chunks_by_file: defaultdict[str, list[str]] = defaultdict(list)
    for chunk_id in knowledge_base.stored_ids():
        chunks_by_file[chunk_id.split("#", 1)[0]].append(chunk_id)
    return chunks_by_file


def _is_complete(chunk_ids: list[str]) -> bool:
    # A file whose upload was interrupted has fewer chunks than its IDs promise,
    # so it is indexed again.
    return bool(chunk_ids) and len(chunk_ids) == int(chunk_ids[0].rsplit("-of-", 1)[1])


def _relative_path(path: Path) -> str:
    return path.relative_to(config.DOCUMENTS_DIR).as_posix()
