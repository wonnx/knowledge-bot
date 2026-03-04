# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Language Policy

**All code comments, commit messages, documentation, and inline annotations MUST be written in English.** No exceptions.

## Project Overview

**Knowledge Bot** — Internal knowledge-based RAG chatbot system.
A general-purpose platform that integrates various data sources (Confluence, Jira, Slack, GitHub, etc.) to search internal documents and provide AI-powered answers.

## Architecture

### Overall Structure
```
[Frontend: Next.js] → [Backend: FastAPI] → [Claude API (Anthropic)]
                                         → [Vector DB (Qdrant)]
                                         → [PostgreSQL]
                                         → [Redis]

[Data Ingestion Pipeline (Celery)] → [Data Sources] → [Vector DB]
```

### Core Components
| Component | Role |
|-----------|------|
| **RAG Engine** | Question → Vector search → Prompt construction → LLM answer |
| **Ingestion Pipeline** | Collect external data sources → Chunking → Embedding → Store in Vector DB |
| **Chat API** | Real-time Q&A, conversation history management |
| **Admin API** | Data source management, sync status, usage monitoring |

### Directory Structure
```
knowledge-bot/
├── backend/                     # FastAPI (Python)
│   ├── app/
│   │   ├── main.py             # FastAPI app entrypoint
│   │   ├── api/                # API endpoints
│   │   │   ├── chat.py         # Chat (Q&A, streaming)
│   │   │   ├── search.py       # Document search
│   │   │   ├── sources.py      # Data source CRUD
│   │   │   └── admin.py        # Admin (sync, monitoring)
│   │   ├── core/               # Core logic
│   │   │   ├── config.py       # Environment variables / settings
│   │   │   ├── auth.py         # Authentication (Google OAuth)
│   │   │   ├── rag_engine.py   # RAG pipeline (search → prompt → LLM)
│   │   │   └── dependencies.py # FastAPI dependency injection
│   │   ├── ingestion/          # Data ingestion pipeline
│   │   │   ├── base.py         # BaseIngester abstract class
│   │   │   ├── confluence.py   # Confluence ingester
│   │   │   ├── jira.py         # Jira ingester
│   │   │   ├── slack.py        # Slack ingester
│   │   │   ├── github.py       # GitHub ingester
│   │   │   ├── chunker.py      # Document chunking strategies
│   │   │   └── embedder.py     # Embedding generation
│   │   ├── models/             # SQLAlchemy ORM models
│   │   │   ├── user.py         # User
│   │   │   ├── conversation.py # Conversation history
│   │   │   ├── source.py       # Data source configuration
│   │   │   └── sync_log.py     # Sync history
│   │   └── services/           # External service wrappers
│   │       ├── vector_store.py # Qdrant client
│   │       ├── llm.py          # Claude API client
│   │       └── cache.py        # Redis cache
│   ├── tasks/
│   │   └── sync.py             # Celery async tasks (sync batch)
│   ├── alembic/                # DB migrations
│   ├── tests/
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/                    # Next.js
│   ├── app/
│   │   ├── chat/               # Chat UI
│   │   ├── search/             # Document search UI
│   │   └── admin/              # Admin dashboard
│   ├── components/
│   ├── package.json
│   └── Dockerfile
│
├── infra/                       # IaC (Terraform or CDK)
├── scripts/                     # Utility scripts
├── docker-compose.yml           # Local dev environment (full stack)
├── docker-compose.dev.yml       # Dev only (DB, Redis, Qdrant)
├── .env.example
├── CLAUDE.md
└── README.md
```

## Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Backend | Python + FastAPI | 3.12+ / 0.110+ |
| RAG Framework | LangChain | 0.3+ |
| Embedding | OpenAI text-embedding-3-small | - |
| Vector DB | Qdrant | latest |
| LLM | Claude API (Anthropic) | claude-sonnet-4-20250514 |
| Database | PostgreSQL | 16 |
| Cache/Queue | Redis | 7 |
| Task Queue | Celery | 5.4+ |
| Frontend | Next.js + Tailwind CSS | 15+ / 4+ |
| Auth | Google OAuth 2.0 | - |
| Container | Docker + Docker Compose | - |
| IaC | Terraform (AWS) | - |

## Development Commands

```bash
# Local infrastructure (PostgreSQL, Redis, Qdrant)
docker compose -f docker-compose.dev.yml up -d

# Run backend
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Celery worker (sync batch)
celery -A tasks.sync worker --loglevel=info

# Run frontend
cd frontend
npm install
npm run dev  # http://localhost:3000

# Full stack (Docker Compose)
docker compose up -d

# Tests
cd backend
pytest
pytest tests/test_rag_engine.py -v

# DB migrations
cd backend
alembic upgrade head          # Run migrations
alembic revision --autogenerate -m "description"  # Generate migration
```

## Key Design Decisions

### Ingestion
- **Plugin pattern**: Extend `BaseIngester` abstract class to add new data sources
- **Incremental sync**: Only update documents changed since last sync (no full sync needed)
- **Metadata preservation**: Store source URL, author, modified date alongside vectors → display sources in answers

### RAG Engine
- **Hybrid Search**: Combine vector similarity search + keyword search
- **Source filtering**: Filter by specific source (Confluence only, Jira only, etc.) when querying
- **Streaming**: Deliver Claude API streaming responses to frontend via SSE
- **Conversation context**: Include previous conversation history to support follow-up questions

### Vector Store
- **Collection strategy**: Separate collections per data source (confluence, jira, slack, etc.)
- **Metadata filters**: Use Qdrant payload filters for source, space, project-level search
- **Embedding cache**: Prevent re-embedding identical documents (content hash based)

### Auth
- **Google OAuth 2.0**: Sign in with company Google Workspace accounts
- **JWT**: Issue JWT tokens after authentication, use Bearer tokens for API requests
- **Roles**: admin (source management, sync), user (chat, search)

## Configuration

Configuration uses a **dual structure of environment variables + config.yaml**:
- **Environment variables**: Secrets (API keys, DB passwords, etc.)
- **config.yaml**: Data source settings, chunking options, sync intervals, etc.

```bash
# .env required environment variables
# LLM
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...          # For embeddings

# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/knowledge_bot

# Redis
REDIS_URL=redis://localhost:6379/0

# Vector DB
QDRANT_URL=http://localhost:6333

# Auth
GOOGLE_CLIENT_ID=...
GOOGLE_CLIENT_SECRET=...
JWT_SECRET=...

# Data Sources (API keys per source)
CONFLUENCE_URL=https://your-domain.atlassian.net
CONFLUENCE_API_TOKEN=...
CONFLUENCE_USERNAME=...

JIRA_URL=https://your-domain.atlassian.net
JIRA_API_TOKEN=...

SLACK_BOT_TOKEN=xoxb-...
GITHUB_TOKEN=ghp_...
```

## API Endpoints

```
# Auth
POST   /api/auth/google          # Google OAuth login
POST   /api/auth/refresh         # Token refresh

# Chat
POST   /api/chat                 # Question → Answer (streaming SSE)
GET    /api/chat/history         # Conversation history list
GET    /api/chat/history/{id}    # Conversation detail

# Search
GET    /api/search?q=...         # Document search (vector search only, no RAG)

# Data source management (admin)
GET    /api/sources              # List connected sources
POST   /api/sources              # Add source
PUT    /api/sources/{id}         # Update source
DELETE /api/sources/{id}         # Delete source
POST   /api/sources/{id}/sync    # Trigger manual sync

# Monitoring (admin)
GET    /api/admin/sync-logs      # Sync history
GET    /api/admin/stats          # Usage statistics
```

## Coding Conventions

### Python (Backend)
- **Python 3.12+**, type hints required
- **async/await** by default (leverage FastAPI async support)
- **Pydantic v2** for request/response schema definitions
- **SQLAlchemy 2.0** async patterns
- Functions/variables: `snake_case`, Classes: `PascalCase`
- Docstrings: Google style
- Formatter: `ruff format`, Linter: `ruff check`

### TypeScript (Frontend)
- **TypeScript** required (no plain JS)
- **App Router** (Next.js 15)
- Components: `PascalCase.tsx`, Utils: `camelCase.ts`
- Formatter: Prettier, Linter: ESLint

### Git
- Commit messages: `type(scope): description` (Conventional Commits)
  - `feat(ingestion): add Slack connector`
  - `fix(rag): improve chunk overlap for better context`
  - `docs: update README with deployment guide`
- Branches: `feature/description`, `fix/description`

## Deployment (AWS)

```
[Route 53] → [ALB] → [ECS Fargate]
                       ├── backend (FastAPI)
                       ├── frontend (Next.js)
                       └── celery-worker
             [RDS PostgreSQL]
             [ElastiCache Redis]
             [Qdrant Cloud] (or self-hosted on EC2)
```

## Ingestion Plugin Pattern

To add a new data source, extend `BaseIngester`:

```python
# backend/app/ingestion/base.py
from abc import ABC, abstractmethod

class BaseIngester(ABC):
    @abstractmethod
    async def fetch_documents(self) -> list[Document]:
        """Fetch documents from the data source"""
        ...

    @abstractmethod
    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor (for incremental sync)"""
        ...

# Example: backend/app/ingestion/notion.py
class NotionIngester(BaseIngester):
    async def fetch_documents(self) -> list[Document]:
        # Collect pages via Notion API
        ...
```
