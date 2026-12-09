import unittest
from dataclasses import dataclass

from src.policies import AdaptiveAuditPolicy


@dataclass(frozen=True)
class Prediction:
    id: int
    confidence: float
    label: str = "DESC"


@dataclass(frozen=True)
class Teacher:
    teacher_label: str


class AdaptiveTests(unittest.TestCase):
    def test_prior_feedback_changes_audits_without_changing_budget(self):
        predictions = [Prediction(i, .25 + i / 300) for i in range(200)]
        policy = AdaptiveAuditPolicy(expected_batch_size=200)
        first = policy.select(predictions, 40, 10, 7)
        self.assertEqual(len(first), 40)
        self.assertEqual(sum(x.reason == "audit" for x in first), 4)
        self.assertTrue(all(x.id >= 40 for x in first if x.reason == "audit"))
        released = {x.id: Teacher("ENTY") for x in first}
        policy.observe(predictions, first, released)
        second = policy.select(predictions, 40, 10, 8)
        self.assertEqual(len(second), 40)
        self.assertEqual(sum(x.reason == "audit" for x in second), 10)
        self.assertEqual(len({x.id for x in second}), 40)

    def test_missing_audit_feedback_is_rejected(self):
        predictions = [Prediction(i, .25 + i / 300) for i in range(200)]
        policy = AdaptiveAuditPolicy(expected_batch_size=200)
        choices = policy.select(predictions, 40, 10, 7)
        with self.assertRaises(ValueError):
            policy.observe(predictions, choices, {})


if __name__ == "__main__":
    unittest.main()
