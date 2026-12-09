import unittest
from dataclasses import dataclass

from src.policies import ConservedAuditBudgetPolicy


@dataclass(frozen=True)
class Prediction:
    id: int
    confidence: float
    label: str = "A"


@dataclass(frozen=True)
class Teacher:
    teacher_label: str


class ConservedBudgetTests(unittest.TestCase):
    def test_exact_stream_budget_changes_with_prior_audits(self):
        policy = ConservedAuditBudgetPolicy(100, batches=10, stream_budget=300)
        counts = []
        for batch in range(10):
            predictions = [Prediction(batch * 100 + i, (i + 1) / 101) for i in range(100)]
            selected = policy.select(predictions, 60, 3, batch + 7)
            counts.append(len(selected))
            self.assertEqual(sum(choice.reason == "audit" for choice in selected), 3)
            self.assertEqual(len({choice.id for choice in selected}), len(selected))
            # First three batches disagree; later audited examples agree.
            teacher = {choice.id: Teacher("B" if batch < 3 else "A")
                       for choice in selected if choice.reason == "audit"}
            policy.observe(predictions, selected, teacher)
        self.assertEqual(sum(counts), 300)
        self.assertEqual(policy.spent, 300)
        self.assertNotEqual(len(set(counts)), 1)
        self.assertTrue(all(3 <= count <= 60 for count in counts))
        self.assertEqual(counts[0], 30)

    def test_previous_audit_feedback_is_required(self):
        policy = ConservedAuditBudgetPolicy(100, batches=2, stream_budget=40)
        batch = [Prediction(i, (i + 1) / 101) for i in range(100)]
        policy.select(batch, 30, 3, 7)
        with self.assertRaisesRegex(ValueError, "feedback is missing"):
            policy.select(batch, 30, 3, 8)

    def test_impossible_cap_is_rejected(self):
        policy = ConservedAuditBudgetPolicy(100, batches=2, stream_budget=100)
        batch = [Prediction(i, (i + 1) / 101) for i in range(100)]
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            policy.select(batch, 30, 3, 7)


if __name__ == "__main__":
    unittest.main()
