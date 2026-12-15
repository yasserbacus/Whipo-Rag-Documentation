"""LlamaIndex adapters for Pinecone's hosted dense, sparse and rerank models."""

from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.embeddings.base_sparse import (
    BaseSparseEmbedding,
    SparseEmbedding,
)
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle
from pinecone import Pinecone

# Pinecone's per-request input limit for its hosted embedding models
EMBED_BATCH_SIZE = 96


class PineconeDenseEmbedding(BaseEmbedding):
    dimension: int
    _client: Pinecone = PrivateAttr()

    def __init__(self, client: Pinecone, **fields: Any) -> None:
        super().__init__(embed_batch_size=EMBED_BATCH_SIZE, **fields)
        self._client = client

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        embeddings = self._client.inference.embed(
            model=self.model_name,
            inputs=texts,
            parameters={"input_type": input_type, "dimension": self.dimension},
        )
        return [embedding.values for embedding in embeddings.data]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([query], "query")[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text], "passage")[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "passage")


class PineconeSparseEmbedding(BaseSparseEmbedding):
    _client: Pinecone = PrivateAttr()

    def __init__(self, client: Pinecone, **fields: Any) -> None:
        super().__init__(embed_batch_size=EMBED_BATCH_SIZE, **fields)
        self._client = client

    def _embed(self, texts: list[str], input_type: str) -> list[SparseEmbedding]:
        embeddings = self._client.inference.embed(
            model=self.model_name,
            inputs=texts,
            # A chunk plus its metadata can exceed the default 512-token window.
            parameters={"input_type": input_type, "max_tokens_per_sequence": 2048},
        )
        return [
            dict(zip(embedding.sparse_indices, embedding.sparse_values, strict=True))
            for embedding in embeddings.data
        ]

    def _get_query_embedding(self, query: str) -> SparseEmbedding:
        return self._embed([query], "query")[0]

    async def _aget_query_embedding(self, query: str) -> SparseEmbedding:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> SparseEmbedding:
        return self._embed([text], "passage")[0]

    async def _aget_text_embedding(self, text: str) -> SparseEmbedding:
        return self._get_text_embedding(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[SparseEmbedding]:
        return self._embed(texts, "passage")


class PineconeRerank(BaseNodePostprocessor):
    model: str
    top_n: int
    _client: Pinecone = PrivateAttr()

    def __init__(self, client: Pinecone, **fields: Any) -> None:
        super().__init__(**fields)
        self._client = client

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        if query_bundle is None:
            raise ValueError("Reranking needs the search query.")
        if not nodes:
            return []
        ranking = self._client.inference.rerank(
            model=self.model,
            query=query_bundle.query_str,
            documents=[
                node.node.get_content(metadata_mode=MetadataMode.EMBED)
                for node in nodes
            ],
            top_n=self.top_n,
            return_documents=False,
            # The default ("NONE") fails on query+passage pairs over 1024 tokens.
            parameters={"truncate": "END"},
        )
        return [
            NodeWithScore(node=nodes[ranked.index].node, score=ranked.score)
            for ranked in ranking.data
        ]
