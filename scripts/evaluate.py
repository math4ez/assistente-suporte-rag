from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.assistant import SupportAssistant


def main() -> None:
    cases = json.loads(
        (Path(__file__).resolve().parent.parent / "data" / "evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    assistant = SupportAssistant()
    correct = 0
    for case in cases:
        result = assistant.ask(case["question"])
        predicted = result.sources[0].document_id if result.sources else None
        ok = predicted == case["expected"]
        correct += int(ok)
        print(f"{'OK ' if ok else 'ERRO'} esperado={case['expected']} obtido={predicted} :: {case['question']}")
    print(f"\nAcurácia de recuperação/fallback: {correct}/{len(cases)} = {correct / len(cases):.1%}")


if __name__ == "__main__":
    main()
