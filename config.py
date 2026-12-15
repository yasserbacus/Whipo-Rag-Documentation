"""Settings for indexing, retrieval and the agent. API keys are read from .env."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

DOCUMENTS_DIR = PROJECT_ROOT / "Whipo Flow"
IMAGE_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

CLAUDE_MODEL = "claude-opus-5-5"
MAX_OUTPUT_TOKENS = 16000
AGENT_EFFORT = "medium"
TRANSCRIPTION_EFFORT = "low"
# LangGraph steps per question: up to five search rounds plus the answer
AGENT_STEP_LIMIT = 12

PINECONE_INDEX = "whipo-docs"
PINECONE_NAMESPACE = "whipo-flow"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"  # the only region on Pinecone's free Starter plan
UPSERT_BATCH_SIZE = 50  # records are ~25 KB each and Pinecone rejects upserts over 2 MB
DELETE_BATCH_SIZE = 1000  # Pinecone's limit of IDs per delete request

DENSE_MODEL = "llama-text-embed-v2"
DENSE_DIMENSION = 1024
SPARSE_MODEL = "pinecone-sparse-english-v0"
RERANK_MODEL = "bge-reranker-v2-m3"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
# Dense vs. sparse weight: 1.0 ranks by semantic score only, 0.0 by keyword score only
HYBRID_ALPHA = 0.5
CANDIDATE_COUNT = 30
RERANK_TOP_N = 6
