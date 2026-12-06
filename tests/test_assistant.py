import json
import os
from pathlib import Path
import unittest

os.environ["ASSISTANT_RETRIEVAL"] = "lexical"

from app.assistant import SupportAssistant


class AssistantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assistant = SupportAssistant()

    def test_answers_with_sources(self):
        result = self.assistant.ask("Minha VPN não conecta quando trabalho de casa")
        self.assertTrue(result.answered)
        self.assertEqual(result.sources[0].document_id, "vpn-nao-conecta")
        self.assertIn("[1]", result.answer)

    def test_fallback_does_not_invent_answer(self):
        result = self.assistant.ask("Qual é a previsão do tempo para amanhã?")
        self.assertFalse(result.answered)
        self.assertEqual(result.sources, [])
        self.assertIn("Não encontrei", result.answer)

    def test_evaluation_set(self):
        cases = json.loads(Path("data/evaluation.json").read_text(encoding="utf-8"))
        correct = 0
        for case in cases:
            result = self.assistant.ask(case["question"])
            predicted = result.sources[0].document_id if result.sources else None
            correct += int(predicted == case["expected"])
        self.assertGreaterEqual(correct / len(cases), 0.9)


if __name__ == "__main__":
    unittest.main()
