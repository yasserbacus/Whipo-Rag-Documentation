"""Index the WHIPO documents in Pinecone, or chat with the agentic RAG assistant."""

import argparse
import logging
import uuid

import anthropic
from langgraph.errors import GraphRecursionError

import agent
import ingest
import knowledge_base
from skills.cited_answer import render_answer


def chat() -> None:
    if not knowledge_base.has_documents():
        raise SystemExit(
            "The Pinecone index is empty. Run `python main.py ingest` first."
        )
    thread_id = uuid.uuid4().hex
    while question := input("\nQuestion (Enter to quit): ").strip():
        try:
            for message in agent.ask(question, thread_id):
                searches = agent.tool_calls(message)
                for search in searches:
                    print(f"  searching: {search['input']['query']}")
                if not searches:
                    print("\n" + render_answer(message["content"]))
        except (anthropic.APIError, GraphRecursionError) as error:
            print(f"\nCould not answer: {error}\nStarting a new conversation.")
            thread_id = uuid.uuid4().hex


def main() -> None:
    # llama-index-readers-file calls logging.basicConfig(level=INFO) on import,
    # which would print every HTTP request; keep the console to warnings.
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["ingest", "chat"],
        help="ingest: index the documents in Pinecone; chat: ask questions about them",
    )
    if parser.parse_args().command == "ingest":
        ingest.run()
    else:
        chat()


if __name__ == "__main__":
    main()
