"""Exercise the actual Strands decorator with a deterministic model provider."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.contracts import Example, Prediction
from src.policies import ConfidencePolicy
from src.runner import BatchConfig, run_experiment
from src.teacher import AIFunctionConfig, AIFunctionTeacher, TeacherError

if importlib.util.find_spec("strands"):
    from strands.models.model import Model
else:
    Model = object


class DeterministicModel(Model):
    """Strands model protocol, with per-call usage and no network access."""

    def __init__(self, label="LOC", usage=True):
        self.label, self.usage = label, usage
        self.calls = 0

    def get_config(self):
        return {"model_id": "test-provider"}

    def update_config(self, **kwargs):
        pass

    async def stream(self, messages, *args, **kwargs):
        self.calls += 1
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": json.dumps({"label": self.label})}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        if self.usage:
            yield {"metadata": {"usage": {"inputTokens": 11, "outputTokens": 3,
                                          "totalTokens": 14}, "metrics": {"latencyMs": 1}}}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        yield {"output": output_model.model_validate({"label": self.label})}


class ConstantStudent:
    def fit(self, labeled_examples):
        self.version = str(len(labeled_examples))
        return self.version

    def predict(self, examples):
        return [Prediction(x.id, "LOC", 1.0, {"LOC": 1.0}, self.version) for x in examples]


@unittest.skipUnless(importlib.util.find_spec("ai_functions") and importlib.util.find_spec("strands"),
                     "install requirements-ai-function.txt")
class AIFunctionTeacherTests(unittest.TestCase):
    def test_decorator_metering_and_runner_integration(self):
        with tempfile.TemporaryDirectory() as directory:
            model = DeterministicModel()
            teacher = AIFunctionTeacher(directory, model=model,
                                        config=AIFunctionConfig(max_function_calls=3))
            items = [Example(str(i), f"Where is city {i}?") for i in range(4)]
            run = run_experiment(items, config=BatchConfig("ai-fn", 7, 2, 2, 1),
                                 student_factory=ConstantStudent,
                                 teacher_factory=lambda: teacher,
                                 policy=ConfidencePolicy(2))
            self.assertEqual(len(run.training_events), 2)
            self.assertEqual(len(teacher.usage_records), 3)
            self.assertEqual(model.calls, 6)  # Strands used two model turns per function.
            self.assertTrue(all(x["model_calls"] == 2 for x in teacher.usage_records))
            self.assertTrue(all(x["input_tokens"] == 22 and x["output_tokens"] == 6
                                for x in teacher.usage_records))
            self.assertEqual(sum(x.teacher_label is not None for x in run.events), 3)
            self.assertTrue(all(x.teacher_cost > 0 for x in run.events if x.teacher_label))
            rows = [json.loads(line) for line in (Path(directory) / "ledger.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 6)
            self.assertTrue(all("Where is" not in json.dumps(x) for x in rows))

    def test_missing_usage_never_releases_label_and_blocks_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher = AIFunctionTeacher(directory, model=DeterministicModel(usage=False))
            with self.assertRaisesRegex(TeacherError, "without complete token usage"):
                teacher.query([Example("a", "Where is LA?")])
            with self.assertRaisesRegex(TeacherError, "unfinished or unmetered"):
                teacher.query([Example("b", "Where is Rome?")])
            rows = [json.loads(line) for line in (Path(directory) / "ledger.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["status"], "unknown")
            self.assertIsNone(rows[-1]["label"])

    def test_closed_output_rejects_unknown_category(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher = AIFunctionTeacher(directory, model=DeterministicModel(label="MISC"))
            with self.assertRaises(TeacherError):
                teacher.query([Example("a", "What is this?")])
            rows = [json.loads(line) for line in (Path(directory) / "ledger.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["status"], "error")
            self.assertIsNone(rows[-1]["label"])


if __name__ == "__main__":
    unittest.main()
