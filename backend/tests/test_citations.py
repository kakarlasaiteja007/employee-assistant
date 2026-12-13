import tempfile
import unittest
from pathlib import Path

from docx import Document as WordDocument
from pypdf import PdfWriter

from app.rag.ingestion.loaders import load_docx, load_pdf
from app.utils.citations import format_source_label, source_filename


class CitationTests(unittest.TestCase):
    def test_normalizes_windows_posix_and_bare_filenames(self):
        cases = (
            (r"C:\company\policies\Policy.pdf", "Policy.pdf"),
            ("/company/policies/Policy.pdf", "Policy.pdf"),
            ("Policy.pdf", "Policy.pdf"),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(source_filename(source), expected)

    def test_formats_one_based_page_and_no_page_labels(self):
        self.assertEqual(
            format_source_label(
                {"source": r"C:\company\policies\Policy.pdf", "page": 2}
            ),
            "Policy.pdf (page 3)",
        )
        self.assertEqual(
            format_source_label({"source": "/company/policies/Handbook.docx", "page": None}),
            "Handbook.docx",
        )
        self.assertEqual(
            format_source_label({"source": "Policy.pdf", "page": True}),
            "Policy.pdf",
        )

    def test_loaders_store_filename_only_sources(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            folder = Path(temporary_directory)
            pdf_path = folder / "Policy.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            with pdf_path.open("wb") as file:
                writer.write(file)

            docx_path = folder / "Handbook.docx"
            word_document = WordDocument()
            word_document.add_paragraph("Employee handbook text.")
            word_document.save(docx_path)

            self.assertEqual(load_pdf(pdf_path)[0].metadata["source"], "Policy.pdf")
            self.assertEqual(load_docx(docx_path)[0].metadata["source"], "Handbook.docx")


if __name__ == "__main__":
    unittest.main()
