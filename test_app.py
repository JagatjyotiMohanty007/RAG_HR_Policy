import io
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject
from streamlit.testing.v1 import AppTest
from app import vector_store as db
from app.pipeline import ingest, ask
from app.llm import MISSING
from app.retrieval import hybrid_search


class Checks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        change = patch.object(db, "DB", Path(temp.name) / "test.sqlite")
        change.start()
        self.addCleanup(change.stop)

    def test_scope(self):
        ingest("a.md", b"# Project amber")
        ingest("b.txt", b"Project blue")
        self.assertEqual(ask("blue", ["a.md"], "Groq", "test"), (MISSING, []))
        ingest("a.md", b"Project red")
        self.assertFalse(hybrid_search("amber", ["a.md"]))
        db.remove_source("a.md")
        self.assertEqual(len(db.sources()), 1)

    def test_docx(self):
        data = io.BytesIO()
        doc = Document()
        doc.add_table(1, 1).cell(0, 0).text = "Orchid"
        doc.save(data)
        ingest("x.docx", data.getvalue())
        self.assertTrue(hybrid_search("orchid", ["x.docx"]))

    def test_pdf(self):
        pdf = PdfWriter()
        pdf.add_blank_page(200, 200)
        page = pdf.add_blank_page(200, 200)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 10 100 Td (violet) Tj ET")
        page[NameObject("/Contents")] = stream
        data = io.BytesIO()
        pdf.write(data)
        self.assertEqual(ingest("a.pdf", data.getvalue()), (1, 1))
        self.assertEqual(hybrid_search("violet", ["a.pdf"])[0]["page"], 2)

    @patch("app.embedding_generator.request", return_value={"embeddings":[[1, 0]]})
    @patch("app.llm.request", return_value={"choices":[{"message":{"content":"green [1]"}}]})
    def test_groq(self, chat, embed):
        ingest("file.txt", b"green", "nomic-embed-text")
        self.assertEqual(ask("color", ["file.txt"], "Groq", "test", "fake")[0], "green [1]")
        self.assertEqual(chat.call_args.args[0], "/chat/completions")

    @patch("app.llm.request", return_value={"message":{"content":"Tuesday [1]"}})
    def test_ui(self, chat):
        app = AppTest.from_file("streamlit_app.py").run()
        app.radio[0].set_value("Ollama").run()
        app.file_uploader[0].upload("sample.txt", b"Meeting on Tuesday", "text/plain").run()
        next(b for b in app.button if b.label == "Index files").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect[0].value, ["sample.txt"])
        app.chat_input[0].set_value("When is the meeting?").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.code[0].value, "Meeting on Tuesday")
        self.assertEqual(chat.call_args.args[0], "/api/chat")
        self.assertEqual(AppTest.from_file("streamlit_app.py").run().multiselect[0].value,
                         ["sample.txt"])


if __name__ == "__main__":
    unittest.main()
