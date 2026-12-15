"""search_documents tool: hybrid retrieval and reranking as citable results."""

import logging

from llama_index.core.schema import BaseNode
from pinecone.errors import PineconeError

import knowledge_base

SEARCH_TOOL = {
    "name": "search_documents",
    "description": (
        "Search the indexed documents with hybrid keyword and semantic retrieval, "
        "then rerank the matches. Returns the most relevant passages, each labeled "
        "with its file path and page. Write specific queries that include key terms "
        "such as feature, policy or status names."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A focused query, e.g. 'refund after cancellation'.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


def search_documents(query: str) -> list[dict]:
    candidates = knowledge_base.retriever().retrieve(query)
    passages = knowledge_base.reranker.postprocess_nodes(candidates, query_str=query)
    return [_as_search_result(passage.node) for passage in passages]


def run_search_tool(tool_call: dict) -> dict:
    tool_result = {"type": "tool_result", "tool_use_id": tool_call["id"]}
    try:
        passages = search_documents(tool_call["input"]["query"])
    except PineconeError as error:
        # The details stay in the local log; Claude only learns the search failed.
        logging.warning("Search failed: %s", error)
        return tool_result | {
            "content": "Search is unavailable right now.",
            "is_error": True,
        }
    return tool_result | {"content": passages or "No matching passages found."}


def _as_search_result(node: BaseNode) -> dict:
    path = node.metadata["file_path"]
    page = node.metadata.get("page_label")
    return {
        "type": "search_result",
        "source": path,
        "title": f"{path}, page {page}" if page else path,
        "content": [{"type": "text", "text": node.get_content()}],
        "citations": {"enabled": True},
    }
