from io import BytesIO
import unittest

import numpy as np
from docx import Document as DocxDocument

from app.knowledge import parse_text_document
from app.retrieval import HybridRetriever
from app.uploads import parse_upload


class FakeEmbedder:
    model_name = "fake-semantic"

    def encode(self, texts):
        vectors = []
        for text in texts:
            normalized = text.lower()
            if any(term in normalized for term in ("senha", "credenciais", "acesso")):
                vectors.append([1.0, 0.0])
            elif any(term in normalized for term in ("vpn", "remota", "remoto")):
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.01, 0.01])
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class SemanticAndUploadTest(unittest.TestCase):
    def test_hybrid_search_finds_paraphrase(self):
        documents = [
            parse_text_document(
                document_id="senha",
                title="Redefinir senha",
                category="Acesso",
                source="teste",
                text="# Redefinir senha\n\nUse a opção de recuperação na tela de entrada.",
            ),
            parse_text_document(
                document_id="vpn",
                title="VPN",
                category="Rede",
                source="teste",
                text="# VPN\n\nVerifique a conexão remota e tente novamente.",
            ),
        ]
        retriever = HybridRetriever(documents, FakeEmbedder())
        result = retriever.search("Perdi minhas credenciais", limit=1)[0]
        self.assertEqual(result.chunk.document_id, "senha")
        self.assertGreater(result.semantic_score, 0.9)

    def test_parse_docx_upload(self):
        buffer = BytesIO()
        document = DocxDocument()
        document.add_heading("Manual do terminal", level=1)
        document.add_paragraph("Reinicie o terminal azul antes de abrir um chamado.")
        document.save(buffer)
        parsed = parse_upload("manual.docx", buffer.getvalue())
        self.assertEqual(parsed.document.chunks[0].section, "Manual do terminal")
        self.assertIn("terminal azul", parsed.document.chunks[0].text)

    def test_rejects_unsupported_upload(self):
        with self.assertRaises(ValueError):
            parse_upload("planilha.xlsx", b"conteudo")


if __name__ == "__main__":
    unittest.main()
