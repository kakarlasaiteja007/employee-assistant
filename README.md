# Employee Assistant

## Problem statement

Employees need quick answers to questions spread across company policy documents,
but finding the relevant passage and checking its source can take time.

## Solution overview

Employee Assistant is a retrieval-augmented chat application for company
documents. It combines lexical and semantic search, reranks candidate passages,
and uses an LLM to answer with sources. Conversation history and a rolling
summary support follow-up questions. The same chat chain powers a Streamlit UI
and a command-line interface; `/ijp` searches internal job postings using
selected employee profile fields.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        Docs[PDF and DOCX documents] --> Loader[Document loader]
        Loader --> Chunking[Chunking]
        Chunking --> Embeddings[OpenAI embeddings]
        Embeddings --> FAISS[(FAISS index and docstore)]
    end
    subgraph Chat
        Query[User query] --> Rewrite[Query rewrite for follow-ups]
        Rewrite --> BM25[BM25 search]
        Rewrite --> Vector[FAISS vector search]
        FAISS --> BM25
        FAISS --> Vector
        BM25 --> RRF[Reciprocal rank fusion]
        Vector --> RRF
        RRF --> Rerank[Cross-encoder reranking]
        Rerank --> Gate[Score gate]
        Gate -->|Pass| LLM[OpenAI LLM]
        Memory[LangGraph history and summary] --> Rewrite
        Memory --> LLM
        LLM --> Result[Answer and sources]
        Gate -->|Refuse| Result
        Result --> Streamlit[Streamlit chat]
        Result --> CLI[CLI chat]
    end
```

The score gate applies to normal questions when reranking is enabled. `/ijp`
uses filtered job-posting candidates and skips the score gate; empty results are
still refused.

## Technology stack

- **Python**, Streamlit and a shared command-line chat.
- **LangChain and LangGraph** for document handling, the chat chain, and
  in-memory conversation history and summaries.
- **OpenAI** for embeddings and answer generation.
- **FAISS**, **BM25Plus** and reciprocal rank fusion for hybrid retrieval.
- **sentence-transformers / PyTorch** for local cross-encoder reranking.
- **pypdf and python-docx** for document loading; **structlog** for logging.

## Project structure

```text
employee-assistant/
|-- backend/
|   |-- app/
|   |   |-- chat_cli.py
|   |   |-- rag/
|   |   |   |-- ingestion/       # loading, chunking, embeddings
|   |   |   |-- retreival/       # BM25, FAISS, hybrid search, reranking
|   |   |   |-- chat_chain.py
|   |   |   `-- slash_commands.py
|   |   `-- utils/               # config, citations, FAISS storage, logging
|   |-- config/config.json
|   |-- resources/               # source PDF and DOCX documents
|   |-- tests/
|   |-- vectorstores/faiss_index/
|   `-- .env.example
|-- frontend/
|   |-- app.py
|   |-- chat_input.py
|   |-- chat_input.js
|   |-- ui_utils.py
|   `-- tests/
|-- requirements.txt
`-- README.md
```

## Environment variables

Set `OPENAI_API_KEY` in the process environment or in `backend/.env`. Use
`backend/.env.example` as the template; never commit your actual key.

## Running the UI

From the repository root, create the shared `myenv` environment if needed,
install dependencies, and start the app:

```powershell
python -m venv myenv
.\myenv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path backend\.env)) { Copy-Item backend\.env.example backend\.env }
# Edit backend\.env and set OPENAI_API_KEY if it is not already configured.
.\myenv\Scripts\python.exe -m streamlit run frontend\app.py
```

Do not overwrite an existing `backend/.env`. **Reload index**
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
skills, certifications, and job grade from the config are sent to the configured
OpenAI service for this command; name, employee ID, location, and salary are
excluded.

## Suggested test questions

These are test prompts, not captured transcripts. Answers depend on the indexed
documents and model; an in-scope question should be answered only when retrieved
passages support it.

### In-scope

- How many days of leave can be carried forward?
- What are the work-from-home eligibility rules?
- What is the employee notice period?
- What holidays are on the company holiday list?
- How is employee attendance recorded and handled?
- What are the criteria for promotion?
- How often are compensation reviews conducted?
- What does the code of conduct prohibit?
- Can I install any software on my company laptop?
- How should I report a lost or stolen company device?
- What are the travel reimbursement limits?
- When is salary paid?
- Does every employee receive the same insurance coverage?
- What is the company's learning or certification reimbursement budget?
- What travel expenses can employees claim?
- What benefits are available to employees?
- `/ijp remote roles`

### Out of scope

The following are relevant workplace questions, but target information not
expected in the current indexed policies. Use them as refusal tests, and review
the retrieved sources if a response is produced because a document may mention a
topic incidentally.

- What is today's cafeteria menu?
- How do I download or correct my payslip?
- How do I submit tax declarations or investment proofs?
- How do I claim a referral bonus?
- What are the office parking rules?
- Is there a company shuttle, and what are its routes?
- How do I book a meeting room?
- How do I cook pasta?

When retrieved passages do not support an answer, the expected response is
`I couldn't find this in the company documents.` and no sources should be shown.
For supported answers, the UI displays source citations in a **Sources**
expander. Use `/exit` in Streamlit to clear the chat. The CLI also supports
`/summary` to view the rolling summary and `/quit` or `/exit` to end the session.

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
.\myenv\Scripts\python.exe -m backend.app.chat_cli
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

The score sample below was retuned on the current FAISS docstore (245 chunks)
using the top 20 BM25 candidates per question and the configured cross-encoder.
The added IT, travel, benefits, and FAQ documents make several previously
out-of-scope topics answerable. This small, hand-selected sample is a starting
point, not a general accuracy guarantee; retune after changes to the model or
source documents.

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
| In | Can I install any software on my company laptop? | 8.538 | Pass |
| In | How should I report a lost or stolen company device? | 4.649 | Pass |
| In | What are the travel reimbursement limits? | -0.132 | Pass |
| In | When is salary paid? | 4.407 | Pass |
| In | Does every employee receive the same insurance coverage? | 8.606 | Pass |
| In | What is the company's learning or certification reimbursement budget? | 1.469 | Pass |
| Out | What is today's cafeteria menu? | -11.108 | Refuse |
| Out | How do I download or correct my payslip? | -3.578 | Refuse |
| Out | How do I submit tax declarations or investment proofs? | -7.529 | Refuse |
| Out | How do I claim an employee referral bonus? | -2.484 | Refuse |
| Out | What are the office parking rules? | -10.213 | Refuse |
| Out | Is there a company shuttle, and what are its routes? | -9.510 | Refuse |
| Out | How do I book a meeting room? | -6.993 | Refuse |

Sample false-refusal rate: 0/14 in-scope questions; sample missed-refusal rate:
0/7 out-of-scope questions. At `-1.5`, the threshold is 0.51 points below the
lowest in-scope sample and 0.98 points above the highest-scoring out-of-scope
sample. The measured rates apply only to these test questions and this index.

## Citations and source metadata

Newly loaded PDF and DOCX chunks store only the source filename. Citation labels
use 1-based page numbers consistently in the prompt, Streamlit UI, and CLI;
internal PDF page metadata remains 0-based. Existing indexes with absolute
Windows or POSIX paths display by filename until reloaded. Two files with the
same filename in different subfolders can collide in source metadata and
citations.

## Key design decisions

- **Hybrid retrieval:** BM25 and FAISS capture complementary lexical and
  semantic matches; reciprocal rank fusion combines their rankings.
- **Local reranking:** a cross-encoder scores the candidate pool before final
  context selection, without a paid reranking API.
- **Grounding safeguards:** a configurable score gate and refusal instruction
  reduce unsupported answers; refusals do not display sources.
- **Shared chat chain:** Streamlit and the CLI use the same retrieval and
  conversation logic, with separate thread IDs.
- **Scoped job search:** `/ijp` restricts retrieval to named job-posting files
  and uses selected professional profile fields.

## Limitations

- OpenAI access and an API key are required for embeddings and chat; API calls
  can incur charges.
- Local reranking requires PyTorch and an initial model download. A cached model
  can be used offline afterward, but OpenAI-backed chat still needs network access.
- Conversation history and summaries are held in memory and do not survive a
  process restart. Reloading the index also resets the active backend context.
- The FAISS docstore uses pickle. Load only indexes created by this application
  or obtained from a trusted source.
- Files with the same name in different subfolders can collide in source
  metadata and citations.
- The score threshold is based on a small, hand-selected sample. Scores do not
  guarantee that an answer is supported, and `/ijp` bypasses this score gate.
