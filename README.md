# 🔮 RAG Chatbot

A full-stack **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload documents and have intelligent conversations with their content.

![RAG Architecture](docs/architecture.png)

## ✨ Features

- 📄 **Multi-format ingestion** — PDF, TXT, Markdown, DOCX
- 🧠 **Semantic search** via ChromaDB + OpenAI embeddings
- 💬 **Conversational memory** — maintains context across turns
- 📎 **Source attribution** — every answer cites the relevant chunks
- 🔄 **MMR retrieval** — Maximal Marginal Relevance for diverse results
- 🌐 **Clean chat UI** — drag-and-drop upload, session management
- ⚡ **FastAPI backend** — async, fully typed, OpenAPI docs included

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Browser                            │
│                     frontend/index.html                         │
└─────────────────────────────┬───────────────────────────────────┘
                              │ REST (JSON)
┌─────────────────────────────▼───────────────────────────────────┐
│                      FastAPI Server                             │
│                      backend/main.py                            │
│                                                                  │
│   POST /upload   →   Ingest & chunk document                   │
│   POST /chat     →   RAG query + LLM response                  │
│   GET  /health   →   Status check                              │
└──────────┬───────────────────────────────────┬──────────────────┘
           │                                  │
┌──────────▼──────────┐            ┌──────────▼──────────────────┐
│    ChromaDB          │            │       OpenAI API            │
│  (Vector Store)      │◄──embed── │  text-embedding-3-small     │
│                      │            │  gpt-4o-mini (chat)         │
│  Persist: ./chroma_db│            └─────────────────────────────┘
└─────────────────────┘
```

**RAG Flow:**
1. User uploads a document → chunked (1000 tokens, 150 overlap) → embedded → stored in ChromaDB
2. User sends a message → embedded → MMR similarity search (top 5 chunks) → chunks + history → GPT → response with sources

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
cd rag-chatbot

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### 3. Run the server

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the UI

Open `frontend/index.html` directly in your browser, or serve it:

```bash
# Option A: Python simple server
cd frontend && python -m http.server 3000
# Then visit http://localhost:3000

# Option B: Just open the file
open frontend/index.html
```

The FastAPI interactive docs are also available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## 📁 Project Structure

```
rag-chatbot/
├── backend/
│   ├── main.py            # FastAPI app & routes
│   ├── rag_pipeline.py    # RAG logic (ingest, embed, retrieve, chat)
│   └── requirements.txt
├── frontend/
│   └── index.html         # Single-file chat UI
├── docs/
│   └── architecture.png
├── .env.example
├── .gitignore
└── README.md
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Server status + indexed chunk count |
| `POST` | `/session/new` | Create a new chat session |
| `DELETE` | `/session/{id}` | Clear session chat history |
| `POST` | `/upload` | Upload & ingest a document |
| `POST` | `/chat` | Send a message, get an answer + sources |
| `GET` | `/documents/count` | Number of indexed chunks |

### Chat request/response

```json
// POST /chat
{
  "session_id": "sess_abc123",
  "message": "What are the main conclusions?"
}

// Response
{
  "session_id": "sess_abc123",
  "answer": "The document concludes that...",
  "sources": [
    {
      "file": "report.pdf",
      "page": 4,
      "snippet": "In conclusion, the results demonstrate..."
    }
  ]
}
```

---

## ⚙️ Configuration

All settings live in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required.** Your OpenAI key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHROMA_DIR` | `./chroma_db` | Vector DB persistence path |
| `PORT` | `8000` | Server port |

---

## 🧪 Testing

```bash
# Test the API directly
curl http://localhost:8000/health

# Upload a test document
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"

# Send a chat message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "message": "Summarize the document"}'
```

---

## 🛣️ Roadmap

- [ ] Streaming responses (SSE)
- [ ] Multi-user auth (JWT)
- [ ] Multiple knowledge bases / namespaces
- [ ] Swap LLM provider (Anthropic, Groq, local Ollama)
- [ ] Docker Compose deployment
- [ ] Evaluation harness (RAGAS)

---

## 📜 License

MIT — see [LICENSE](LICENSE)

---

## 🙏 Built With

- [LangChain](https://www.langchain.com/) — RAG orchestration
- [ChromaDB](https://www.trychroma.com/) — vector store
- [FastAPI](https://fastapi.tiangolo.com/) — API server
- [OpenAI](https://openai.com/) — embeddings + LLM
