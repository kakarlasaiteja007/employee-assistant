# employee-assistant
An interactive chat assistant designed to help employees know about various policies in the company they are working in. 

## Running the UI

From the repository root, create a shared environment and start the app:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

Set `OPENAI_API_KEY` in `backend/.env` or the process environment. The sidebar
lists supported documents in `backend/resources`; **Reload index** re-embeds them
and overwrites the configured FAISS index. Embedding and chat calls can incur API
charges. Only load a FAISS index from a trusted source because its docstore uses
pickle. After an index reload, displayed messages remain, but the model's
in-memory conversation context resets.

## Logging

The backend uses `structlog` for structured JSON application logs on stderr.
Import `get_logger(__name__)` from `app.utils.logging` in application modules;
the first call configures logging at INFO level unless the host has already
configured structlog. Logs contain operational metadata, not document text,
queries, embeddings, or API keys. Errors remain visible to callers.

Future FastAPI entry points can configure structlog before importing application
modules to integrate with their standard-library or Uvicorn logging setup.
Existing Uvicorn handlers are not modified by the default configuration.

## RAG chat

The shared chat chain combines BM25 and FAISS retrieval, answers with the
configured OpenAI chat model, and keeps LangChain message history per session.
Older turns are compacted into a rolling summary after eight messages; the summary
and recent turns are used for follow-up questions. Session state is checkpointed
in memory for the lifetime of the Python process.

Set `OPENAI_API_KEY` in `backend/.env` or the process environment and ensure the
configured FAISS index exists. From the repository root, start the command-line
chat using the same environment:

```powershell
.\.venv\Scripts\python.exe -m backend.app.chat_cli
```

The Streamlit UI uses the same chain, with a separate thread ID for each chat.
