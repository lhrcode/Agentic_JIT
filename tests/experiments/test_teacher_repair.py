import json
import tempfile
import unittest
from pathlib import Path

from src.contracts import Example
from src.teacher import BudgetLimits, DeepSeekTeacher, TeacherConfig
from examples.annotate_parallel import run_parallel


def answer(raw, number):
    return {"id": f"reply-{number}", "model": "deepseek-flash",
            "system_fingerprint": "same-backend", "usage": {
                "prompt_tokens": 25, "completion_tokens": 5,
                "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 25},
            "choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}


class TeacherRepairTests(unittest.TestCase):
    def test_explicit_alias_is_canonicalized_and_logged(self):
        config = TeacherConfig(labels=("topping_up_by_card", "other"),
                               task_description="Classify banking intents.",
                               annotation_version="bank-test-alias-v1",
                               label_aliases=(("top_up_by_card", "topping_up_by_card"),))
        calls = []

        def transport(payload, key, timeout):
            calls.append(payload)
            return answer("top_up_by_card", len(calls))

        with tempfile.TemporaryDirectory() as temp:
            teacher = DeepSeekTeacher(temp, config=config, limits=BudgetLimits(2, 1),
                                      api_key="test-only", transport=transport)
            result = teacher.query([Example("x", "How can I top up a card?")])
            self.assertEqual(result[0].teacher_label, "topping_up_by_card")
            self.assertEqual(len(calls), 1)
            ledger = [json.loads(line) for line in (Path(temp) / "ledger.jsonl").read_text().splitlines()]
            self.assertTrue(ledger[-1]["annotation"]["normalization_applied"])

    def test_invalid_label_triggers_distinct_bounded_repair_request(self):
        config = TeacherConfig(labels=("topping_up_by_card", "other"),
                               task_description="Classify banking intents.",
                               annotation_version="bank-test-repair-v1", repair_on_invalid=True)
        calls = []

        def transport(payload, key, timeout):
            calls.append(payload)
            return answer("invented_label" if len(calls) == 1 else "other", len(calls))

        with tempfile.TemporaryDirectory() as temp:
            teacher = DeepSeekTeacher(temp, config=config, limits=BudgetLimits(2, 1),
                                      api_key="test-only", transport=transport)
            result = teacher.query([Example("x", "A banking question")])
            self.assertEqual(result[0].teacher_label, "other")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1]["messages"][-2]["content"], "invented_label")
            ledger = [json.loads(line) for line in (Path(temp) / "ledger.jsonl").read_text().splitlines()]
            finishes = [row for row in ledger if row["kind"] == "finish"]
            self.assertEqual([row["outcome"] for row in finishes], ["invalid_label", "ok"])
            self.assertTrue(finishes[-1]["annotation"]["repair_applied"])
            self.assertEqual(finishes[-1]["annotation"]["input_tokens"], 50)

    def test_parallel_shard_retry_uses_repair_request(self):
        config = TeacherConfig(labels=("topping_up_by_card", "other"),
                               task_description="Classify banking intents.",
                               annotation_version="bank-test-parallel-repair-v1", repair_on_invalid=True)
        calls = []

        def transport(payload, key, timeout):
            calls.append(payload)
            return answer("invented_label" if len(calls) == 1 else "other", len(calls))

        with tempfile.TemporaryDirectory() as temp:
            report = run_parallel([Example("x", "A banking question")], temp,
                                  limits=BudgetLimits(2, 1), config=config, workers=1,
                                  api_key="test-only", transport=transport)
            self.assertTrue(report["published"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1]["messages"][-2]["content"], "invented_label")


if __name__ == "__main__":
    unittest.main()
