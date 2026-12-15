"""Pinecone-backed LlamaIndex index: hybrid storage, retrieval and reranking."""

from functools import cache

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

import config
from pinecone_inference import (
    PineconeDenseEmbedding,
    PineconeRerank,
    PineconeSparseEmbedding,
)

_pinecone = Pinecone()
_dense_embedding = PineconeDenseEmbedding(
    _pinecone, model_name=config.DENSE_MODEL, dimension=config.DENSE_DIMENSION
)
_sparse_embedding = PineconeSparseEmbedding(_pinecone, model_name=config.SPARSE_MODEL)
reranker = PineconeRerank(
    _pinecone, model=config.RERANK_MODEL, top_n=config.RERANK_TOP_N
)


def _vector_store() -> PineconeVectorStore:
    return PineconeVectorStore(
        pinecone_index=_pinecone.index(config.PINECONE_INDEX),
        namespace=config.PINECONE_NAMESPACE,
        add_sparse_vector=True,
        sparse_embedding_model=_sparse_embedding,
        batch_size=config.UPSERT_BATCH_SIZE,
    )


def has_documents() -> bool:
    if not _pinecone.indexes.exists(config.PINECONE_INDEX):
        return False
    stats = _pinecone.index(config.PINECONE_INDEX).describe_index_stats()
    return config.PINECONE_NAMESPACE in stats.namespaces


def stored_ids() -> list[str]:
    if not has_documents():
        return []
    index = _pinecone.index(config.PINECONE_INDEX)
    return [
        record.id
        for page in index.list(namespace=config.PINECONE_NAMESPACE)
        for record in page.vectors
    ]


def add(nodes: list[BaseNode]) -> None:
    if not nodes:
        return
    if not _pinecone.indexes.exists(config.PINECONE_INDEX):
        _pinecone.indexes.create(
            name=config.PINECONE_INDEX,
            spec=ServerlessSpec(
                cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION
            ),
            dimension=config.DENSE_DIMENSION,
            # Hybrid queries score dense and sparse vectors by dot product.
            metric="dotproduct",
        )
    VectorStoreIndex(
        nodes,
        storage_context=StorageContext.from_defaults(vector_store=_vector_store()),
        embed_model=_dense_embedding,
        show_progress=True,
    )


def delete(ids: list[str]) -> None:
    if not ids:
        return
    index = _pinecone.index(config.PINECONE_INDEX)
    for start in range(0, len(ids), config.DELETE_BATCH_SIZE):
        index.delete(
            ids=ids[start : start + config.DELETE_BATCH_SIZE],
            namespace=config.PINECONE_NAMESPACE,
        )


@cache
def retriever() -> BaseRetriever:
    index = VectorStoreIndex.from_vector_store(
        _vector_store(), embed_model=_dense_embedding
    )
    return index.as_retriever(
        vector_store_query_mode=VectorStoreQueryMode.HYBRID,
        similarity_top_k=config.CANDIDATE_COUNT,
        alpha=config.HYBRID_ALPHA,
        vector_store_kwargs={"include_values": False},
    )
