# Repolytix

AI-powered codebase intelligence platform that analyzes repository structure, symbols, imports, dependencies, semantic chunks, hybrid retrieval, grounded RAG answers, and architecture/impact reports.

## Architecture

| Phase | Package | Status |
|---|---|---|
| 1. Repository Ingestion | `app/ingestion/` | Implemented & tested |
| 2. Tree-sitter Parsing | `app/parsing/parser.py` | Implemented & tested |
| 2.5. Symbol Extraction | `app/parsing/symbol_extractor.py` | Implemented & tested |
| 3. Import & Dependency Analysis | `app/analysis/` | Implemented & tested |
| 4. Semantic Code Chunking | `app/chunking/` | Implemented & tested |
| 5. Embeddings & Vector Storage | `app/indexing/` | Implemented & tested (ML adapters lazy-loaded) |
| 6. Hybrid Retrieval Engine | `app/retrieval/` | Implemented & tested |
| 7. Custom RAG Pipeline | `app/rag/` | Implemented & tested (no LangChain) |
| 8. Backend API | `app/api/` | Service tested; FastAPI adapter lazy-loaded |
| 9. Frontend | `frontend/` | React + TypeScript scaffold (not yet `npm install`-built) |
| 10. Advanced Code Intelligence | `app/intelligence/` | Implemented & tested |
| 11. Production Infrastructure | `app/infrastructure/` | Implemented & tested (Postgres DDL ready) |
| 12. Testing & Deployment | `Dockerfile`, `.github/workflows/ci.yml` | Added |

## Local Setup & Tests (Windows PowerShell)

```powershell
cd E:\Development\Repolytix
.\.venv\Scripts\Activate.ps1
python -m compileall -q app tests
python -m pytest -v
```

## Optional Production Extras

Core analysis, chunking, BM25/hybrid retrieval, SQLite metadata, RAG orchestration, citation validation, and intelligence modules use Python 3.11+ stdlib plus `tree-sitter` and `tree-sitter-language-pack`.

Install optional extras when you finalize your models/server:

```powershell
pip install sentence-transformers chromadb fastapi uvicorn
```

To start the React + TypeScript frontend scaffold:

```powershell
cd E:\Development\Repolytix\frontend
npm install
npm run dev
```

## Security Design

- Static analysis only: repository code is never executed, imported, or installed (`setup.py` is parsed via `ast.parse`).
- Strict symlink and repository-boundary checks across ingestion, discovery, manifest loading, chunking, and local storage.
- Retrieved source blocks are wrapped in `<source>` untrusted-data tags for prompt-injection resistance.
- Sliding-window per-client rate limiting protects public deployments without requiring an app login key.
- Flexible LLM keys: supports a server default LLM key from environment variables plus per-request visitor-supplied LLM keys (never persisted or logged on the server), with SSRF protection on custom HTTPS base URLs.

