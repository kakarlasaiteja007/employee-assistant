import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from structlog.testing import capture_logs

from app.rag.retreival import reranker


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "reranker": {
                "enabled": True,
                "model": "test/model",
                "top_k": 2,
                "min_score": 0.3,
            }
        }
        self.documents = [Document(page_content=text) for text in ("one", "two", "three")]
        config_patch = patch.object(reranker, "get_retrieval_config", return_value=self.config)
        config_patch.start()
        self.addCleanup(config_patch.stop)

    def test_orders_scores_stably_and_respects_limits(self):
        encoder = Mock()
        encoder.predict.return_value = [0.2, 0.9, 0.9]
        with patch.object(reranker, "_load_model", return_value=encoder) as load:
            results = reranker.rerank_documents(
                "question", [self.documents[0], (self.documents[1], 0.4), self.documents[2]]
            )
            one_result = reranker.rerank_documents("question", self.documents, top_k=1)
        self.assertEqual(results, [(self.documents[1], 0.9), (self.documents[2], 0.9)])
        self.assertEqual(one_result, [(self.documents[1], 0.9)])
        load.assert_called_with("test/model")
        encoder.predict.assert_called_with([("question", doc.page_content) for doc in self.documents])

    def test_disabled_keeps_hybrid_order_scores_and_does_not_load_model(self):
        self.config["reranker"]["enabled"] = False
        candidates = [(self.documents[0], 0.8), (self.documents[1], 0.5), (self.documents[2], 0.2)]
        with patch.object(reranker, "_load_model") as load:
            self.assertEqual(reranker.rerank_documents("question", candidates), candidates[:2])
            self.assertEqual(reranker.rerank_documents("question", [self.documents[0]]), [(self.documents[0], 0.0)])
        load.assert_not_called()

    def test_invalid_inputs_and_configuration(self):
        for query in ("", "  ", "!!!"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                reranker.rerank_documents(query, self.documents)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                reranker.rerank_documents("question", self.documents, top_k=limit)
        for candidate in (("bad", 1), (), (self.documents[0],), (self.documents[0], "bad"), 2):
            with self.subTest(candidate=candidate), self.assertRaises(TypeError):
                reranker.rerank_documents("question", [candidate])
        for key, value in (
            ("enabled", 1),
            ("model", ""),
            ("top_k", None),
            ("min_score", None),
            ("min_score", "0.3"),
            ("min_score", True),
            ("min_score", float("nan")),
        ):
            with self.subTest(key=key):
                original = self.config["reranker"][key]
                self.config["reranker"][key] = value
                with self.assertRaises(ValueError):
                    reranker.rerank_documents("question", [])
                self.config["reranker"][key] = original
        missing_score = self.config["reranker"].pop("min_score")
        with self.assertRaises(ValueError):
            reranker.rerank_documents("question", [])
        self.config["reranker"]["min_score"] = missing_score
        with patch.object(reranker, "_load_model") as load:
            self.assertEqual(reranker.rerank_documents("question", []), [])
            load.assert_not_called()

    def test_load_failure_is_logged_and_surfaces_a_clear_error(self):
        module = SimpleNamespace(CrossEncoder=Mock(side_effect=OSError("private details")))
        reranker._load_model.cache_clear()
        self.addCleanup(reranker._load_model.cache_clear)
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            with capture_logs() as events:
                with self.assertRaisesRegex(RuntimeError, "Unable to load the reranker model"):
                    reranker.rerank_documents("question", self.documents)
        self.assertEqual(events[0]["event"], "retrieval.reranker_load_failed")
        self.assertEqual(events[0]["error_type"], "OSError")
        self.assertNotIn("private details", str(events))

    def test_model_is_cached_by_name(self):
        factory = Mock(return_value=object())
        reranker._load_model.cache_clear()
        self.addCleanup(reranker._load_model.cache_clear)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(CrossEncoder=factory)}):
            self.assertIs(reranker._load_model("test/model"), reranker._load_model("test/model"))
        factory.assert_called_once_with("test/model")


if __name__ == "__main__":
    unittest.main()
