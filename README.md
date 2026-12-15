# Agentic RAG Knowledge Assistant

A multi-document Q&A agent for a private folder of PDF and HTML documents (`Whipo Flow/`), with a browser front end for chatting and uploading new documents. LlamaIndex chunks the documents and indexes them in Pinecone with dense and sparse vectors, re-indexing only files that are new or edited. In a LangGraph agent, Claude runs hybrid searches whose matches are reranked, then answers with citations to the exact file and page.

## Stack

- **Languages:** Python
- **Models:** Claude API (claude-opus-5-5) for the agent; Pinecone-hosted llama-text-embed-v2 (dense embeddings), pinecone-sparse-english-v0 (sparse embeddings) and bge-reranker-v2-m3 (reranking)
- **Tools:** LlamaIndex (loading, chunking, indexing, retrieval), Pinecone (serverless vector database and inference API), Anthropic Python SDK, Streamlit (browser front end)
- **AI frameworks:** LangGraph
- **Virtual environment:** venv, Docker

## Top Dependencies

- anthropic (Claude Messages API calls for the agent, with native citations)
- langgraph (agent graph that loops between Claude and the search tool, with per-conversation memory)
- llama-index-core (document loading, sentence chunking, vector index and hybrid retriever)
- llama-index-readers-file (PDF and HTML readers)
- llama-index-vector-stores-pinecone (stores LlamaIndex chunks with dense and sparse vectors in Pinecone and queries them)
- pinecone (index management plus hosted embedding and rerank inference)
- streamlit (browser chat and document upload pages)
- python-dotenv (loads API keys from `.env`)

## Project Hierarchy

```
Whipo-Rag-Documentation/
├── app.py
├── main.py
├── agent.py
├── ingest.py
├── knowledge_base.py
├── pinecone_inference.py
├── llm.py
├── config.py
├── skills/
│   ├── __init__.py
│   └── cited_answer.py
├── tools/
│   ├── __init__.py
│   └── search_documents.py
├── .streamlit/
│   └── config.toml
├── Whipo Flow/                    # your documents (PDF, HTML); not in git
│   └── Uploads/                   # files added through the upload page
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
| `app.py` | Streamlit front end with two pages: Chat (questions with cited answers and the searches Claude ran) and Upload documents (saves PDF or HTML files to `Whipo Flow/Uploads/` and indexes them) |
| `main.py` | Command-line entry point; runs `ingest` or the terminal `chat` loop that prints each search and the cited answer |
| `ingest.py` | Fingerprints each PDF and HTML file by path, content and index settings, skips byte-identical copies, indexes only new, edited or incompletely uploaded files, and removes chunks of deleted or replaced files; also saves uploads safely |
| `knowledge_base.py` | Pinecone-backed LlamaIndex index: creates the serverless index, lists, adds and deletes chunks, and provides the hybrid retriever and the reranker |
| `pinecone_inference.py` | LlamaIndex adapters for Pinecone's hosted dense embedding, sparse embedding and rerank models |
| `agent.py` | LangGraph graph in which `call_model` (Claude) and `run_searches` (parallel searches) loop until Claude answers; keeps each conversation's history in memory |
| `llm.py` | Claude client; `ask_claude` sends Messages API requests with an effort level and server-side refusal fallbacks |
| `config.py` | Paths, model names, Pinecone index settings, chunking and retrieval parameters; loads `.env` |
| `skills/cited_answer.py` | System prompt for grounded answers, the refusal reply, and `cited_text` / `render_answer`, which turn Claude's citations into numbered sources |
| `tools/search_documents.py` | The `search_documents` tool: its schema, hybrid retrieval plus reranking, and conversion of passages into citable search results |
| `.streamlit/config.toml` | Front-end settings: reachable from this computer only, 50 MB upload limit, no usage statistics, no error details in the browser |
| `Whipo Flow/` | The documents the assistant answers from; kept out of git and the Docker image because they are private |
| `Dockerfile` | Python 3.12 image of the code, run as a non-root user; runs `main.py` (`chat` by default) or the front end |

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
streamlit run app.py     # browser front end at http://localhost:8501

# or from the terminal
python main.py ingest    # index new and edited documents
python main.py chat      # ask questions; an empty line quits

# or in Docker (the documents folder is mounted, not copied into the image)
docker build -t whipo-rag .
docker run --rm -p 127.0.0.1:8501:8501 --env-file .env -v "$PWD/Whipo Flow:/app/Whipo Flow" --entrypoint streamlit whipo-rag run app.py --server.address=0.0.0.0
```

**Sample usage:** (illustrative: the documents, policy and file names below are invented, and Claude's wording varies between runs)

```
$ python main.py ingest
Indexed 1 new or edited files (12 chunks), removed 1 old versions or deleted files, skipped 11 unchanged files.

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

1. `app.py` shows the Chat and Upload documents pages; `main.main()` does the same work from the terminal with the `ingest` or `chat` command.
2. On upload, `ingest.save_upload()` keeps only each file's bare name and saves PDF or HTML files to `Whipo Flow/Uploads/`, then `ingest.run()` starts.
3. `ingest.run()` fingerprints every PDF and HTML file in `Whipo Flow/` with `_find_documents()`, skipping byte-identical copies, and compares the fingerprints with the chunk IDs `knowledge_base.stored_ids()` lists from Pinecone.
4. `_chunk()` loads only new, edited or incompletely indexed files with LlamaIndex's `SimpleDirectoryReader` (PDFs page by page, HTML with `HTMLTagReader`), keeps file path and page as metadata, and `SentenceSplitter` cuts them into overlapping 512-token chunks named after the file's fingerprint.
5. `knowledge_base.add()` creates the Pinecone index if it is missing and upserts each chunk with a dense vector (`PineconeDenseEmbedding`) and a sparse vector (`PineconeSparseEmbedding`) from `pinecone_inference.py`; only then does `knowledge_base.delete()` remove chunks of deleted or replaced files.
6. On the Chat page (or `main.chat()`), `knowledge_base.has_documents()` is checked, then each question goes to `agent.ask()` with the conversation's thread id.
7. In the LangGraph graph, `call_model` sends the conversation to Claude with the `search_documents` tool, and `route` passes any tool calls to `run_searches`.
8. `run_searches` runs `run_search_tool()` (`tools/search_documents.py`) for every query in parallel: `knowledge_base.retriever()` pulls 30 hybrid (dense and sparse) candidates from Pinecone, and `knowledge_base.reranker` keeps the best 6.
9. The passages go back to `call_model` as citable `search_result` blocks, and Claude either searches again (up to five rounds per question) or answers, citing the passages it used.
10. The answer is shown with numbered citations and sources: by `cited_text()` on the Chat page, or `render_answer()` in the terminal (`skills/cited_answer.py`).

Should a problem arise along this pipeline, the flow above can help you visualize where it went wrong.

## License

---

Created by Joshua Yasser Bacus
