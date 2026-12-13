import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from openai import OpenAIError
from structlog.testing import capture_logs

from app.rag.ingestion import chunking, embedders, loaders
from app.rag import chat_chain
from app.rag.retreival import bm25_search, reranker, vector_search
from app.utils import config


class LoggingTests(unittest.TestCase):
    def test_default_logger_emits_json_to_stderr(self):
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "from app.utils.logging import get_logger; "
                "get_logger('test').info('operation.completed', count=2)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(process.stdout, "")
        event = json.loads(process.stderr)
        self.assertEqual(event["event"], "operation.completed")
        self.assertEqual(event["component"], "test")
        self.assertEqual(event["level"], "info")
        self.assertEqual(event["count"], 2)
        self.assertIn("timestamp", event)

    def test_ingestion_and_retrieval_log_counts_without_text(self):
        private_text = "sensitive holiday policy"
        document = Document(page_content=private_text, metadata={"source": "private.docx"})
        encoder = Mock()
        encoder.predict.return_value = [0.8]
        with patch.object(reranker, "_load_model", return_value=encoder):
            with capture_logs() as events:
                chunks = chunking.chunk_documents([document])
                results = bm25_search.bm25_search("holiday", chunks)
                reranker.rerank_documents("holiday", results)

        by_name = {event["event"]: event for event in events}
        self.assertEqual(by_name["ingestion.documents_chunked"]["chunk_count"], 1)
        self.assertEqual(by_name["retrieval.bm25_completed"]["result_count"], 1)
        self.assertEqual(by_name["retrieval.reranking_completed"]["candidate_count"], 1)
        self.assertEqual(by_name["retrieval.reranking_completed"]["result_count"], 1)
        self.assertEqual(
            by_name["retrieval.reranking_completed"]["model"],
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )
        self.assertNotIn(private_text, str(events))
        self.assertNotIn("holiday", str(events))
        self.assertNotIn("private.docx", str(events))

    def test_reranking_failure_logs_type_without_sensitive_content(self):
        encoder = Mock()
        encoder.predict.side_effect = RuntimeError("private query and document")
        with patch.object(reranker, "_load_model", return_value=encoder):
            with capture_logs() as events:
                with self.assertRaises(RuntimeError):
                    reranker.rerank_documents(
                        "private query", [Document(page_content="private document")]
                    )
        self.assertEqual(events[0]["event"], "retrieval.reranking_failed")
        self.assertEqual(events[0]["error_type"], "RuntimeError")
        self.assertNotIn("private", str(events))

    def test_answer_not_found_log_contains_only_safe_gate_metrics(self):
        document = Document(
            page_content="private document passage",
            metadata={"source": "private-policy.pdf"},
        )

        class FakeDocstore:
            def search(self, _document_id):
                return document

        class FakeStore:
            index_to_docstore_id = {0: "doc"}
            docstore = FakeDocstore()

        class UnusedModel:
            def invoke(self, _messages):
                raise AssertionError("Answer model must not be called for a rejected score")

        chain = chat_chain.create_chat_chain(vector_store=FakeStore(), chat_model=UnusedModel())
        with patch.object(chat_chain, "hybrid_search", return_value=[(document, 0.1)]):
            with patch.object(chat_chain, "rerank_documents", return_value=[(document, -0.5)]):
                with patch.object(
                    chat_chain,
                    "get_reranker_config",
                    return_value={
                        "enabled": True,
                        "model": "test/model",
                        "top_k": 5,
                        "min_score": 0.2,
                    },
                ):
                    with capture_logs() as events:
                        result = chain.invoke(
                            {"question": "private query"},
                            config={"configurable": {"thread_id": "safe-log"}},
                        )
        event = next(item for item in events if item["event"] == "chat.answer_not_found")
        self.assertEqual(event["reason"], "below_min_score")
        self.assertEqual(event["candidate_count"], 1)
        self.assertEqual(event["top_score"], -0.5)
        self.assertEqual(event["min_score"], 0.2)
        self.assertNotIn("private", str(events))
        self.assertEqual(result["sources"], [])

    def test_embedding_error_logged_and_propagated_without_error_message(self):
        class FailingModel:
            def embed_documents(self, texts):
                raise OpenAIError("sensitive provider message")

        with patch.object(embedders, "get_embedding_model", return_value=FailingModel()):
            with capture_logs() as events:
                with self.assertRaises(OpenAIError):
                    embedders.embed_documents([Document(page_content="private text")])
        self.assertEqual(events[0]["event"], "embedding.request_failed")
        self.assertEqual(events[0]["error_type"], "OpenAIError")
        self.assertNotIn("sensitive provider message", str(events))
        self.assertNotIn("private text", str(events))

    def test_load_failures_are_logged_and_propagated(self):
        with patch.object(config, "CONFIG_PATH", Path("nonexistent-config.json")):
            with capture_logs() as events:
                with self.assertRaises(RuntimeError):
                    config.load_config()
        self.assertEqual(events[0]["event"], "config.load_failed")

        with capture_logs() as events:
            with self.assertRaises(OSError):
                loaders.load_pdf("nonexistent.pdf")
        self.assertEqual(events[0]["event"], "ingestion.pdf_load_failed")

        with patch.object(
            vector_search,
            "load_config",
            return_value={
                "vector_store": {"type": "faiss", "faiss_path": "nonexistent-index"}
            },
        ):
            with capture_logs() as events:
                with self.assertRaises(FileNotFoundError):
                    vector_search.load_faiss_index()
        self.assertEqual(events[0]["event"], "faiss.index_missing")


if __name__ == "__main__":
    unittest.main()
