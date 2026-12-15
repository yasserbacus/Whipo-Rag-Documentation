# Agentic RAG Knowledge Assistant

A multi-document Q&A agent for a private folder of product documents (`Whipo Flow/`): PDFs, HTML pages and images such as app screenshots. LlamaIndex chunks the documents and indexes them in Pinecone with dense and sparse vectors. In a LangGraph agent, Claude runs hybrid searches whose matches are reranked, then answers with citations to the exact file and page.

## Stack

- **Languages:** Python
- **Models:** Claude API (claude-opus-5-5) for the agent and image transcription; Pinecone-hosted llama-text-embed-v2 (dense embeddings), pinecone-sparse-english-v0 (sparse embeddings) and bge-reranker-v2-m3 (reranking)
- **Tools:** LlamaIndex (loading, chunking, indexing, retrieval), Pinecone (serverless vector database and inference API), Anthropic Python SDK
- **AI frameworks:** LangGraph
- **Virtual environment:** venv, Docker

## Top Dependencies

- anthropic (Claude Messages API calls for the agent, native citations and image transcription)
- langgraph (agent graph that loops between Claude and the search tool, with per-conversation memory)
- llama-index-core (document loading, sentence chunking, vector index and hybrid retriever)
- llama-index-readers-file (PDF and HTML readers)
- llama-index-vector-stores-pinecone (stores LlamaIndex chunks with dense and sparse vectors in Pinecone and queries them)
- pinecone (index management plus hosted embedding and rerank inference)
- python-dotenv (loads API keys from `.env`)

## Project Hierarchy

```
Whipo-Rag-Documentation/
├── main.py
├── agent.py
├── ingest.py
├── knowledge_base.py
├── pinecone_inference.py
├── llm.py
├── config.py
├── skills/
│   ├── __init__.py
│   ├── cited_answer.py
│   └── image_transcription.py
├── tools/
│   ├── __init__.py
│   └── search_documents.py
├── Whipo Flow/                    # your documents (PDF, HTML, images); not in git
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Modules

| Module | Description |
|---|---|
| `main.py` | Entry point; runs the `ingest` or `chat` command and the chat loop that prints each search and the cited answer |
| `ingest.py` | Finds the documents and skips byte-identical copies, loads them with LlamaIndex readers, keeps only file path and page as metadata, chunks them and sends the chunks to the knowledge base |
| `knowledge_base.py` | Pinecone-backed LlamaIndex index: creates the serverless index, replaces the stored chunks on each ingest, and provides the hybrid retriever and the reranker |
| `pinecone_inference.py` | LlamaIndex adapters for Pinecone's hosted dense embedding, sparse embedding and rerank models |
| `agent.py` | LangGraph graph in which `call_model` (Claude) and `run_searches` (parallel searches) loop until Claude answers; keeps each conversation's history in memory |
| `llm.py` | Shared Claude client; `ask_claude` sends Messages API requests with an effort level and server-side refusal fallbacks |
| `config.py` | Paths, model names, Pinecone index settings, chunking and retrieval parameters; loads `.env` |
| `skills/cited_answer.py` | System prompt for grounded answers, the refusal reply, and `render_answer`, which numbers Claude's citations and lists their sources |
| `skills/image_transcription.py` | LlamaIndex reader that has Claude transcribe each screenshot or design board so it can be indexed as text |
| `tools/search_documents.py` | The `search_documents` tool: its schema, hybrid retrieval plus reranking, and conversion of passages into citable search results |
| `Whipo Flow/` | The documents the assistant answers from; kept out of git and the Docker image because they are private |
| `Dockerfile` | Python 3.12 image of the code, run as a non-root user; runs `main.py` (`chat` by default) |

## Setup

- **Prerequisites:** Python 3.12; a Pinecone account (the free Starter plan is enough); Claude API access through a Claude Console account (sign in with Anthropic's `ant` CLI, or use an API key)
- **Environment variables:**
  - `PINECONE_API_KEY`: Pinecone API key for the vector index, hosted embeddings and reranking
  - `ANTHROPIC_API_KEY`: optional Claude API key, only needed if you don't sign in with `ant auth login`. Leave the line commented out otherwise, because an empty value overrides the sign-in.
- **Install:**

```bash
python3.12 -m venv .venv          # Windows: py -3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then set PINECONE_API_KEY
ant auth login                    # or set ANTHROPIC_API_KEY in .env
```

## Project Flow

**To run the project:**

```bash
python main.py ingest    # index the documents; run again after they change
python main.py chat      # ask questions; an empty line quits

# or in Docker (the documents are mounted, not copied into the image)
docker build -t whipo-rag .
docker run --rm --env-file .env -v "$PWD/Whipo Flow:/app/Whipo Flow:ro" whipo-rag ingest
docker run --rm -it --env-file .env whipo-rag chat
```

**Sample usage:** (illustrative: the documents, policy and file names below are invented, and Claude's wording varies between runs)

```
$ python main.py chat

Question (Enter to quit): How long do refunds take, and who pays the fee if an order is cancelled?
  searching: refund processing time
  searching: cancellation fee responsibility

Refunds go back to the original payment method within 5 business days[1]. If the customer cancels, the service fee is not refunded; if the seller cancels, the customer gets the full amount back, including the fee[2].

Sources:
  [1] Policies/refund_policy.pdf, page 2
  [2] Policies/cancellation_policy.pdf, page 4
```

**The project will run the following steps:**

1. `main.main()` reads the command and runs `ingest.run()` for `ingest` or `main.chat()` for `chat`.
2. `ingest.run()` collects the PDFs, HTML pages and images in `Whipo Flow/` with `_find_documents()`, skipping byte-identical copies.
3. LlamaIndex's `SimpleDirectoryReader` loads each file: PDFs page by page, HTML pages with `HTMLTagReader`, and each image with `ImageTranscriptionReader` (`skills/image_transcription.py`), which has Claude transcribe it through `llm.ask_claude()`.
4. `_keep_source_metadata()` reduces each document's metadata to its relative path and page, and `SentenceSplitter` cuts the documents into overlapping 512-token chunks.
5. `knowledge_base.rebuild()` creates the Pinecone index if it is missing, upserts each chunk with a dense vector (`PineconeDenseEmbedding`) and a sparse vector (`PineconeSparseEmbedding`) from `pinecone_inference.py`, and only then deletes the previous chunks.
6. `main.chat()` checks `knowledge_base.has_documents()`, then passes each question to `agent.ask()` with the conversation's thread id.
7. In the LangGraph graph, `call_model` sends the conversation to Claude with the `search_documents` tool, and `route` passes any tool calls to `run_searches`.
8. `run_searches` runs `run_search_tool()` (`tools/search_documents.py`) for every query in parallel: `knowledge_base.retriever()` pulls 30 hybrid (dense and sparse) candidates from Pinecone, and `knowledge_base.reranker` keeps the best 6.
9. The passages go back to `call_model` as citable `search_result` blocks, and Claude either searches again (up to five rounds per question) or answers, citing the passages it used.
10. `main.chat()` prints each search as it starts, then the answer formatted by `render_answer()` (`skills/cited_answer.py`) with numbered citations and their sources.

Should a problem arise along this pipeline, the flow above can help you visualize where it went wrong.

## License

---

Created by Joshua Yasser Bacus
