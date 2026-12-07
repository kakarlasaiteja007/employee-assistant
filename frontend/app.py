import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.rag.chat_chain import RAGChatChain, create_chat_chain
from backend.app.rag.slash_commands import parse_command
from backend.app.utils.logging import get_logger
from chat_input import render_chat_input
from ui_utils import (
    DOCUMENTS_DIR,
    INDEX_LOCK,
    get_index_path,
    index_fingerprint,
    list_documents,
    open_documents_folder,
    rebuild_index,
)


logger = get_logger(__name__)
st.set_page_config(page_title="Employee Assistant", layout="wide")


@st.cache_resource
def load_chat_chain(
    index_path: str, fingerprint: tuple[tuple[int, int], ...]
) -> tuple[RAGChatChain, str]:
    """Load one chain per index version and share it across UI reruns."""
    return create_chat_chain(), str(uuid4())


def render_message(message: dict) -> None:
    """Render a saved chat message and any associated sources."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    page = source.get("page")
                    label = source.get("source", "Unknown source")
                    if isinstance(page, int) and not isinstance(page, bool):
                        label = f"{label} (page {page + 1})"
                    st.text(str(label))


def reset_context() -> None:
    """Start a new backend conversation without erasing displayed messages."""
    st.session_state.thread_id = str(uuid4())
    st.session_state.chain_id = None
    if st.session_state.messages:
        st.session_state.context_reset_notice = True


def clear_chat() -> None:
    """Clear displayed messages and start a fresh conversation."""
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid4())
    st.session_state.chain_id = None
    st.session_state.context_reset_notice = False


if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())
if "chain_id" not in st.session_state:
    st.session_state.chain_id = None
if "context_reset_notice" not in st.session_state:
    st.session_state.context_reset_notice = False

st.title("Employee Assistant")

try:
    index_path = get_index_path()
    documents = list_documents(DOCUMENTS_DIR)
    with INDEX_LOCK:
        fingerprint = index_fingerprint(index_path)
except Exception as error:
    logger.error("ui.initialization_failed", error_type=type(error).__name__)
    st.error(f"Unable to read documents or index configuration: {error}")
    st.stop()

with st.sidebar:
    st.header("Documents")
    if not documents:
        st.info("No supported documents found.")

    st.caption("The folder opens on the machine running this app.")
    if st.button("Open documents folder"):
        try:
            open_documents_folder(DOCUMENTS_DIR)
        except (OSError, RuntimeError) as error:
            logger.error("ui.open_documents_failed", error_type=type(error).__name__)
            st.error(f"Unable to open the documents folder: {error}")

    if st.button("Reload index"):
        try:
            with st.spinner("Reloading index..."):
                with INDEX_LOCK:
                    old_fingerprint = index_fingerprint(index_path)
                    try:
                        document_count, chunk_count = rebuild_index(documents)
                    except Exception:
                        if index_fingerprint(index_path) != old_fingerprint:
                            load_chat_chain.clear()
                            reset_context()
                        raise
                    load_chat_chain.clear()
                    reset_context()
                    fingerprint = index_fingerprint(index_path)
                    if fingerprint is None:
                        raise RuntimeError("The rebuilt FAISS index is incomplete")
            st.success(f"Indexed {document_count} documents and {chunk_count} chunks.")
        except Exception as error:
            logger.error("ui.index_reload_failed", error_type=type(error).__name__)
            st.error(f"Unable to reload the index: {error}")
            with INDEX_LOCK:
                fingerprint = index_fingerprint(index_path)

    if fingerprint is None:
        st.caption("Index last built: Not built")
    else:
        index_modified = fingerprint[0][0] / 1_000_000_000
        st.caption(
            f"Index last built: {datetime.fromtimestamp(index_modified):%Y-%m-%d %H:%M:%S}"
        )
        if any(document.modified.timestamp() > index_modified for document in documents):
            st.warning("Documents changed since last index. Click Reload index.")

    if st.button("Clear chat"):
        clear_chat()

if fingerprint is None:
    st.info("No FAISS index found. Click Reload index to create it.")

if st.session_state.context_reset_notice:
    st.info("The index changed. Earlier messages remain visible, but chat context was reset.")

messages_container = st.container()
with messages_container:
    for message in st.session_state.messages:
        render_message(message)

question = render_chat_input(disabled=fingerprint is None)
command, _ = parse_command(question or "")
if question and command and command.action == "clear_chat":
    clear_chat()
    st.rerun()
elif question:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    with messages_container:
        render_message(user_message)
    try:
        with st.spinner("Thinking..."):
            with INDEX_LOCK:
                current_fingerprint = index_fingerprint(index_path)
                if current_fingerprint is None:
                    raise FileNotFoundError("The FAISS index is missing or incomplete")
                chain, chain_id = load_chat_chain(str(index_path), current_fingerprint)
                if st.session_state.chain_id not in (None, chain_id):
                    reset_context()
                    st.info(
                        "The index changed. Earlier messages remain visible, "
                        "but chat context was reset."
                    )
                st.session_state.chain_id = chain_id
                result = chain.invoke(
                    {"question": question},
                    config={"configurable": {"thread_id": st.session_state.thread_id}},
                )
        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
        }
        st.session_state.messages.append(assistant_message)
        with messages_container:
            render_message(assistant_message)
    except Exception as error:
        logger.error("ui.chat_failed", error_type=type(error).__name__)
        st.error(f"Unable to answer the question: {error}")
