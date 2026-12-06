import os
from pathlib import Path
import tempfile
import unittest

os.environ["ASSISTANT_RETRIEVAL"] = "lexical"
os.environ["ASSISTANT_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.db")

from fastapi.testclient import TestClient

from app.main import app


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_and_documents(self):
        self.assertEqual(self.client.get("/health").json()["documents"], 12)
        self.assertEqual(len(self.client.get("/documents").json()), 12)

    def test_upload_index_ask_and_delete_document(self):
        content = (
            "# Procedimento do cofre digital\n\n"
            "Para liberar o cofre digital, valide o crachá no terminal azul "
            "e confirme o código temporário com a equipe de segurança."
        ).encode("utf-8")
        response = self.client.post(
            "/documents/upload",
            files={"file": ("cofre-digital.md", content, "text/markdown")},
            data={"title": "Cofre digital", "category": "Segurança"},
        )
        self.assertEqual(response.status_code, 201, response.text)
        payload = response.json()
        self.assertTrue(payload["indexed"])
        self.assertGreaterEqual(payload["chunks"], 1)

        duplicate = self.client.post(
            "/documents/upload",
            files={"file": ("cofre-digital.md", content, "text/markdown")},
        )
        self.assertEqual(duplicate.status_code, 409)

        answer = self.client.post(
            "/ask", json={"question": "Como libero o cofre digital?"}
        ).json()
        self.assertTrue(answer["answered"])
        self.assertEqual(answer["sources"][0]["document_id"], payload["id"])

        deleted = self.client.delete(f"/documents/{payload['id']}")
        self.assertEqual(deleted.status_code, 200)

    def test_ask_feedback_and_metrics(self):
        response = self.client.post("/ask", json={"question": "Esqueci minha senha"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["answered"])
        feedback = self.client.post(
            "/feedback",
            json={"interaction_id": payload["interaction_id"], "helpful": True},
        )
        self.assertEqual(feedback.status_code, 201)
        metrics = self.client.get("/metrics").json()
        self.assertGreaterEqual(metrics["interactions"], 1)
        self.assertEqual(metrics["helpful_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()


class ExternalSourceApiTest(unittest.TestCase):
    def test_microsoft_learn_search_and_ask_fallback(self):
        from app import main
        from app.microsoft_learn import ExternalResult

        original_search = main.microsoft_learn.search
        main.microsoft_learn.search = lambda query, limit=3: [
            ExternalResult(
                title="Outlook não sincroniza",
                excerpt="Verifique a conexão e reinicie o Outlook.",
                url="https://learn.microsoft.com/troubleshoot/outlook",
            )
        ]
        try:
            search = TestClient(app).post(
                "/external/microsoft-learn/search",
                json={"query": "Outlook não sincroniza", "limit": 1},
            )
            self.assertEqual(search.status_code, 200)
            self.assertEqual(search.json()["provider"], "Microsoft Learn MCP")

            answer = TestClient(app).post(
                "/ask",
                json={
                    "question": "zxqw vbnm kjhg",
                    "include_external": True,
                },
            )
            self.assertEqual(answer.status_code, 200)
            self.assertEqual(answer.json()["mode"], "external")
            self.assertEqual(len(answer.json()["external_sources"]), 1)
        finally:
            main.microsoft_learn.search = original_search
