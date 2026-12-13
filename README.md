# employee-assistant
An interactive chat assistant designed to help employees know about various policies in the company they are working in. 

## Running the UI

From the repository root, create a shared environment and start the app:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

Set `OPENAI_API_KEY` in `backend/.env` or the process environment. **Reload index**
re-embeds supported documents in `backend/resources` and overwrites the
configured FAISS index. Embedding and chat calls can incur API
charges. Only load a FAISS index from a trusted source because its docstore uses
pickle. After an index reload, displayed messages remain, but the model's
in-memory conversation context resets.
Type `/` in the chat input to see available slash commands; submit `/exit` to
clear the current chat and start a new conversation. Use `/ijp` or
`/ijp <preferences>` to find suitable internal jobs. It searches only indexed
files named `KST-Tech-Job-Postings.docx` or `KST-Tech-Job-Postings.pdf` in
`backend/resources` (including subfolders). Click **Reload index** after adding
or changing these files. The employee's job title, department, experience,
skills, and certifications from the config are sent to the configured OpenAI
service for this command; name, employee ID, location, and salary are excluded.

## Logging

The backend uses `structlog` for structured JSON application logs on stderr.
Import `get_logger(__name__)` from `app.utils.logging` in application modules;
the first call configures logging at INFO level unless the host has already
configured structlog. Logs contain operational metadata, not document text,
queries, embeddings, or API keys. Errors remain visible to callers.

Future FastAPI entry points can configure structlog before importing application
modules to integrate with their standard-library or Uvicorn logging setup.
Existing Uvicorn handlers are not modified by the default configuration.

## Employee configuration

`backend/config/config.json` contains an `employee` object. Application code can
read it with `get_employee_config()` or retrieve a field with
`get_employee_detail(field)` from `app.utils.config`. The `/ijp` command uses
the professional fields listed above. The config file is tracked by Git, so employee details may be
included in commits; avoid committing sensitive information.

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

## Reranking

Chat retrieves `retrieval.candidate_k` candidates using BM25 and FAISS with RRF,
then reranks them locally before sending the final context to the LLM. This also
applies to `/ijp` after its source filter. `retrieval.reranker.enabled` controls
reranking, `model` selects the cross-encoder (default
`cross-encoder/ms-marco-MiniLM-L-6-v2`), `top_k` limits the final context, and
`min_score` configures the normal-chat answer gate.
When disabled, the hybrid ranking is retained and truncated to `top_k`.
The model downloads on first use and is cached locally; subsequent runs can use
the cached model offline. Model loading failures are reported rather than
silently skipping reranking.

## Hallucination handling

For regular policy questions, the app reranks hybrid candidates and compares the
highest cross-encoder score with `retrieval.reranker.min_score` (`-1.5` in the
current config). Below threshold or with no results, it returns
`I couldn't find this in the company documents.` without calling the answer
model. The system prompt also requires that exact reply for unsupported
questions and disallows outside policy knowledge and guessing. A refusal never
includes sources. Empty `/ijp` results use the same reply; `/ijp` skips the score
gate because its profile-built search query is not comparable to a direct user
question. Disabling reranking also disables score gating; empty results are still
refused.

The threshold was tuned offline using top-20 BM25 candidates from the existing
index and the configured cross-encoder. This small, hand-selected sample is a
starting point, not a general accuracy guarantee; retune if the model or source
documents change.

| Scope | Question | Top score | Result at -1.5 |
|---|---|---:|---|
| In | How many days of leave can be carried forward? | 7.776 | Pass |
| In | What are the work-from-home eligibility rules? | 3.729 | Pass |
| In | What is the employee notice period? | 3.910 | Pass |
| In | What holidays are on the company holiday list? | 5.875 | Pass |
| In | How is employee attendance recorded and handled? | 7.085 | Pass |
| In | What are the criteria for promotion? | 4.412 | Pass |
| In | How often are compensation reviews conducted? | -0.987 | Pass |
| In | What does the code of conduct prohibit? | 2.202 | Pass |
| Out | What is the IT laptop policy? | -3.801 | Refuse |
| Out | What are the travel reimbursement limits? | -4.803 | Refuse |
| Out | What health insurance coverage is available? | -6.357 | Refuse |
| Out | What is on the cafeteria menu today? | -11.219 | Refuse |
| Out | What is the CEO salary? | -6.157 | Refuse |
| Out | How do I cook pasta? | -11.065 | Refuse |

Sample false-refusal rate: 0/8 in-scope questions; sample missed-refusal rate:
0/6 out-of-scope questions. The -1.5 threshold leaves 0.51 score points above
the lowest in-scope sample and 2.30 below the highest out-of-scope sample,
slightly favoring refusal over unsupported answers. For example, asking “What
is on the cafeteria menu today?” returns exactly:
“I couldn't find this in the company documents.”

## Citations and source metadata

Newly loaded PDF and DOCX chunks store only the source filename. Citation labels
use 1-based page numbers consistently in the prompt, Streamlit UI, and CLI;
internal PDF page metadata remains 0-based. Existing indexes with absolute
Windows or POSIX paths display by filename until reloaded. Two files with the
same filename in different subfolders can collide in source metadata and
citations.
