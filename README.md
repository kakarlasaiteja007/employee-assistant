# employee-assistant
An interactive chat assistant designed to help employees know about various policies in the company they are working in. 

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
configured FAISS index exists. From `backend/`, start the command-line chat with:

```powershell
.\myenv\Scripts\python.exe -m app.chat_cli
```

The same chain can be called from a future Streamlit chat. Keep a distinct thread
ID in `st.session_state` for each UI chat, and reuse the process-wide chain:

```python
from uuid import uuid4
import streamlit as st

from app.rag.chat_chain import get_chat_chain

if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = str(uuid4())

chat = get_chat_chain()
response = chat.invoke(
    {"question": prompt},
    config={"configurable": {"thread_id": st.session_state.chat_session_id}},
)
st.write(response["answer"])
```

`response` also includes retrieved `sources` and the current rolling `summary`.
The chain exposes `get_history(thread_id)` and `get_summary(thread_id)` for
rendering conversation state in the UI.
