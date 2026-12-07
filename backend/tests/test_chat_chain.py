import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app import chat_cli
from app.rag import chat_chain


class _FakeDocstore:
    def __init__(self, documents):
        self.documents = documents

    def search(self, document_id):
        return self.documents[document_id]


class _FakeVectorStore:
    def __init__(self, documents):
        self.index_to_docstore_id = {
            index: str(index) for index in range(len(documents))
        }
        self.docstore = _FakeDocstore(
            {str(index): document for index, document in enumerate(documents)}
        )


class _FakeChatModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        system_text = messages[0].content
        if "Update a concise" in system_text:
            return AIMessage(content="Summary of prior policy conversation.")
        if "Rewrite the latest user message" in system_text:
            return AIMessage(content="standalone search query")
        return AIMessage(content="Grounded policy answer.")


class RAGChatChainTests(unittest.TestCase):
    def setUp(self):
        self.document = Document(
            page_content="Employees may request leave through the HR portal.",
            metadata={"source": "leave-policy.pdf", "page": 2},
        )
        self.store = _FakeVectorStore([self.document])
        self.model = _FakeChatModel()
        self.chain = chat_chain.create_chat_chain(
            vector_store=self.store,
            chat_model=self.model,
            summary_trigger_messages=4,
            summary_retain_messages=2,
        )

    def test_invoke_uses_hybrid_search_and_keeps_session_history(self):
        with patch.object(
            chat_chain,
            "hybrid_search",
            return_value=[(self.document, 0.5)],
        ) as search:
            response = self.chain.invoke(
                {"question": "How do I request leave?"},
                config={"configurable": {"thread_id": "chat-a"}},
            )
            follow_up = self.chain.invoke(
                {"question": "Where do I submit it?"},
                config={"configurable": {"thread_id": "chat-a"}},
            )

        self.assertEqual(response["answer"], "Grounded policy answer.")
        self.assertEqual(
            response["sources"],
            [{"source": "leave-policy.pdf", "page": 2}],
        )
        self.assertEqual(follow_up["answer"], "Grounded policy answer.")
        self.assertEqual(search.call_count, 2)
        self.assertEqual(search.call_args_list[0].args[0], "How do I request leave?")
        self.assertEqual(search.call_args_list[1].args[0], "standalone search query")
        self.assertEqual(len(self.chain.get_history("chat-a")), 4)
        self.assertEqual(self.chain.get_history("chat-a")[0].content, "How do I request leave?")
        self.assertEqual(self.chain.get_history("chat-b"), [])

    def test_old_messages_are_summarized_and_compacted(self):
        with patch.object(
            chat_chain,
            "hybrid_search",
            return_value=[(self.document, 0.5)],
        ):
            for question in ("First", "Second", "Third"):
                self.chain.invoke(
                    {"question": question},
                    config={"configurable": {"thread_id": "chat-a"}},
                )

        self.assertEqual(
            self.chain.get_summary("chat-a"),
            "Summary of prior policy conversation.",
        )
        self.assertEqual(len(self.chain.get_history("chat-a")), 4)
        self.assertEqual(
            self.chain.get_history("chat-a")[0].content,
            "Second",
        )
        self.assertTrue(any("Update a concise" in call[0].content for call in self.model.calls))

    def test_blank_question_is_rejected(self):
        with self.assertRaises(ValueError):
            self.chain.invoke(
                {"question": "  "},
                config={"configurable": {"thread_id": "chat-a"}},
            )

    def test_thread_id_is_required(self):
        with self.assertRaises(ValueError):
            self.chain.invoke(
                {"question": "How do I request leave?"},
                config={"configurable": {}},
            )


class ChatCLITests(unittest.TestCase):
    def test_answer_has_blank_lines_with_and_without_sources(self):
        for sources in ([], [{"source": "policy.pdf", "page": 2}]):
            with self.subTest(sources=sources):
                chat = Mock()
                chat.invoke.return_value = {"answer": "Policy answer.", "sources": sources}
                output = StringIO()
                with patch.object(chat_cli, "get_chat_chain", return_value=chat):
                    with patch("builtins.input", side_effect=["Question", "/quit"]):
                        with redirect_stdout(output):
                            chat_cli.main()
                self.assertIn("\n\nAssistant: Policy answer.\n\n", output.getvalue())
                if sources:
                    self.assertIn("Sources: policy.pdf (page 2)\n", output.getvalue())


if __name__ == "__main__":
    unittest.main()
