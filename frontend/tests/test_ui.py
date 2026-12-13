import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "frontend"))

import ui_utils
import chat_input
from backend.app.rag import chat_chain


class UIFunctionTests(unittest.TestCase):
    def test_lists_supported_files_recursively_and_excludes_office_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "nested").mkdir()
            (folder / "nested" / "policy.PDF").write_bytes(b"pdf")
            (folder / "policy.docx").write_bytes(b"docx")
            (folder / "~$policy.docx").write_bytes(b"lock")
            (folder / "notes.txt").write_text("unsupported")
            documents = ui_utils.list_documents(folder)
            self.assertEqual(
                {document.path.name for document in documents},
                {"policy.PDF", "policy.docx"},
            )
            self.assertEqual({document.size for document in documents}, {3, 4})

    def test_index_fingerprint_requires_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(ui_utils.index_fingerprint(folder))
            (folder / "index.faiss").write_bytes(b"index")
            self.assertIsNone(ui_utils.index_fingerprint(folder))
            (folder / "index.pkl").write_bytes(b"docstore")
            self.assertIsNotNone(ui_utils.index_fingerprint(folder))

    def test_open_folder_uses_platform_launcher_and_surfaces_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for platform, command in (("darwin", "open"), ("linux", "xdg-open")):
                with self.subTest(platform=platform):
                    with patch.object(ui_utils.sys, "platform", platform):
                        with patch.object(ui_utils.subprocess, "run") as run:
                            ui_utils.open_documents_folder(folder)
                            run.assert_called_once_with([command, str(folder)], check=True)
            with patch.object(ui_utils.sys, "platform", "win32"):
                with patch.object(ui_utils.os, "startfile", create=True) as start:
                    ui_utils.open_documents_folder(folder)
                    start.assert_called_once_with(str(folder))
            with patch.object(ui_utils.sys, "platform", "linux"):
                with patch.object(ui_utils.subprocess, "run", side_effect=OSError("missing")):
                    with self.assertRaises(OSError):
                        ui_utils.open_documents_folder(folder)

    def test_rebuild_uses_existing_pipeline_and_counts_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "one.docx").write_bytes(b"x")
            (folder / "two.pdf").write_bytes(b"x")
            files = ui_utils.list_documents(folder)
            chunks = [
                Document(page_content="one", metadata={"source": str(files[0].path)}),
                Document(page_content="two", metadata={"source": str(files[1].path)}),
                Document(page_content="three", metadata={"source": str(files[1].path)}),
            ]
            with patch.object(ui_utils, "load_documents", return_value=["loaded"]) as load:
                with patch.object(ui_utils, "chunk_documents", return_value=chunks):
                    with patch.object(ui_utils, "embed_documents", return_value=[[1.0]] * 3):
                        with patch.object(ui_utils, "store_embeddings") as store:
                            self.assertEqual(ui_utils.rebuild_index(files), (2, 3))
            load.assert_called_once_with([item.path for item in files])
            store.assert_called_once_with(chunks, [[1.0]] * 3)


class StreamlitUITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.documents = self.root / "documents"
        self.documents.mkdir()
        (self.documents / "policy.docx").write_bytes(b"policy")
        self.index = self.root / "index"
        self.index.mkdir()
        self.pending_question = None
        self.patches = [
            patch.object(ui_utils, "DOCUMENTS_DIR", self.documents),
            patch.object(ui_utils, "get_index_path", return_value=self.index),
            patch.object(chat_input, "render_chat_input", side_effect=self._chat_input),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.app = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=20)

    def _write_index(self, contents=b"index"):
        (self.index / "index.faiss").write_bytes(contents)
        (self.index / "index.pkl").write_bytes(contents)

    def _chat_input(self, *, disabled):
        self.input_disabled = disabled
        question, self.pending_question = self.pending_question, None
        return question

    def _submit(self, question):
        self.pending_question = question
        self.app.run()

    def test_missing_index_prompts_reload_without_loading_chain(self):
        with patch.object(chat_chain, "create_chat_chain") as create:
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.title[0].value, "Employee Assistant")
        self.assertFalse(any("policy.docx" in item.value for item in self.app.sidebar.text))
        self.assertTrue(any("Click Reload index" in item.value for item in self.app.info))
        self.assertTrue(self.input_disabled)
        create.assert_not_called()

    def test_chat_reload_and_clear_use_new_context_and_keep_visible_history(self):
        self._write_index()
        first_chain = Mock()
        first_chain.invoke.return_value = {
            "answer": "First answer",
            "sources": [{"source": r"C:\policies\policy.pdf", "page": 0}],
        }
        second_chain = Mock()
        second_chain.invoke.return_value = {"answer": "Second answer", "sources": []}

        def rebuild(documents):
            self.assertEqual(len(documents), 1)
            self._write_index(b"new index")
            return 1, 3

        with patch.object(chat_chain, "create_chat_chain", side_effect=[first_chain, second_chain]) as create:
            with patch.object(ui_utils, "rebuild_index", side_effect=rebuild):
                self.app.run()
                self._submit("First question")
                self.assertFalse(self.app.exception)
                self.assertEqual(len(self.app.chat_message), 2)
                self.assertTrue(any("page 1" in item.value for item in self.app.text))
                self.assertTrue(any("policy.pdf" in item.value for item in self.app.text))
                first_thread = first_chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"]

                self._submit("Follow-up question")
                self.assertEqual(create.call_count, 1)
                self.assertEqual(
                    first_chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"],
                    first_thread,
                )
                self.assertEqual(len(self.app.chat_message), 4)

                self.app.button[1].click().run()
                self.assertFalse(self.app.exception)
                self.assertTrue(any("Indexed 1 documents and 3 chunks." in item.value for item in self.app.success))
                self.assertEqual(len(self.app.chat_message), 4)
                self.assertTrue(any("context was reset" in item.value for item in self.app.info))

                self._submit("Second question")
                self.assertFalse(self.app.exception)
                self.assertEqual(create.call_count, 2)
                second_thread = second_chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"]
                self.assertNotEqual(first_thread, second_thread)
                self.assertEqual(len(self.app.chat_message), 6)

                self.app.button[2].click().run()
                self.assertEqual(len(self.app.chat_message), 0)
                self.assertFalse(self.app.exception)

    def test_reload_failure_is_reported_without_success(self):
        with patch.object(ui_utils, "rebuild_index", side_effect=RuntimeError("test failure")):
            self.app.run()
            self.app.button[1].click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("test failure" in item.value for item in self.app.error))
        self.assertEqual(len(self.app.success), 0)

    def test_external_index_change_loads_new_chain_and_warns(self):
        self._write_index()
        first_chain = Mock()
        first_chain.invoke.return_value = {"answer": "First answer", "sources": []}
        second_chain = Mock()
        second_chain.invoke.return_value = {"answer": "Second answer", "sources": []}
        with patch.object(chat_chain, "create_chat_chain", side_effect=[first_chain, second_chain]):
            self.app.run()
            self._submit("First question")
            first_thread = first_chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"]
            self._write_index(b"external update")
            self._submit("Follow-up")
            self.assertFalse(self.app.exception)
            self.assertTrue(any("context was reset" in item.value for item in self.app.info))
            second_thread = second_chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"]
            self.assertNotEqual(first_thread, second_thread)
            self.assertEqual(len(self.app.chat_message), 4)

    def test_exit_clears_history_and_uses_a_new_thread_without_querying_model(self):
        self._write_index()
        chain = Mock()
        chain.invoke.return_value = {"answer": "Answer", "sources": []}
        with patch.object(chat_chain, "create_chat_chain", return_value=chain):
            self.app.run()
            self._submit("First question")
            first_thread = chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"]
            self._submit("/exit")
            self.assertFalse(self.app.exception)
            self.assertEqual(len(self.app.chat_message), 0)
            self.assertEqual(chain.invoke.call_count, 1)
            self._submit("New question")
            second_thread = chain.invoke.call_args.kwargs["config"]["configurable"]["thread_id"]
            self.assertNotEqual(first_thread, second_thread)
            self.assertEqual(chain.invoke.call_count, 2)

    def test_ijp_is_listed_and_sent_with_optional_text(self):
        self._write_index()
        chain = Mock()
        chain.invoke.return_value = {"answer": "Matching jobs", "sources": []}
        self.assertIn("/ijp", [command["name"] for command in chat_input.SLASH_COMMANDS])
        with patch.object(chat_chain, "create_chat_chain", return_value=chain):
            self.app.run()
            self._submit("/ijp remote roles")
        self.assertFalse(self.app.exception)
        self.assertEqual(chain.invoke.call_args.args[0], {"question": "/ijp remote roles"})


if __name__ == "__main__":
    unittest.main()
