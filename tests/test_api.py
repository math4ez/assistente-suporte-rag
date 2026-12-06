import os
from pathlib import Path
import tempfile
import unittest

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
