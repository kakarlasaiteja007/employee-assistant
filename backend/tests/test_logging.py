import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from openai import OpenAIError
from structlog.testing import capture_logs

from app.rag.ingestion import chunking, embedders, loaders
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
        with capture_logs() as events:
            chunks = chunking.chunk_documents([document])
            results = bm25_search.bm25_search("holiday", chunks)
            reranker.rerank_documents("holiday", results)

        by_name = {event["event"]: event for event in events}
        self.assertEqual(by_name["ingestion.documents_chunked"]["chunk_count"], 1)
        self.assertEqual(by_name["retrieval.bm25_completed"]["result_count"], 1)
        self.assertEqual(by_name["retrieval.reranking_completed"]["candidate_count"], 1)
        self.assertNotIn(private_text, str(events))
        self.assertNotIn("holiday", str(events))
        self.assertNotIn("private.docx", str(events))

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
