import unittest
from dataclasses import dataclass

from src.policies import ConfidencePolicy, MixedAuditPolicy, ThresholdCapPolicy, UniformRandomPolicy


@dataclass(frozen=True)
class Prediction:
    id: int
    confidence: float
    label: str = "ignored"


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.batch = [Prediction(i, i / 200) for i in range(200)]

    def test_equal_budget_and_legal_audits(self):
        baseline = ConfidencePolicy(200).select(self.batch, 40, 0, 7)
        low_ids = {item.id for item in baseline}
        self.assertEqual(low_ids, set(range(40)))
        for audit_count in (4, 10):
            chosen = MixedAuditPolicy(200).select(self.batch, 40, audit_count, 7)
            self.assertEqual(len(chosen), 40)
            self.assertEqual(len({item.id for item in chosen}), 40)
            self.assertEqual([x.id for x in chosen if x.reason == "fallback"],
                             list(range(40 - audit_count)))
            audits = [x for x in chosen if x.reason == "audit"]
            self.assertEqual(len(audits), audit_count)
            self.assertTrue(all(x.id not in low_ids for x in audits))
        random = UniformRandomPolicy(200).select(self.batch, 40, 0, 7)
        self.assertEqual(len(random), 40)
        self.assertEqual(len({item.id for item in random}), 40)
        self.assertTrue(all(x.reason == "random" for x in random))

    def test_ties_and_input_order_are_reproducible(self):
        tied = [Prediction(i, 0.5) for i in reversed(range(200))]
        self.assertEqual([x.id for x in ConfidencePolicy().select(tied, 40, 0, 1)],
                         list(range(40)))
        for policy, audits in ((MixedAuditPolicy(), 4), (UniformRandomPolicy(), 0)):
            first = policy.select(tied, 40, audits, 42)
            self.assertEqual(first, policy.select(list(reversed(tied)), 40, audits, 42))
            self.assertEqual(first, policy.select(tied, 40, audits, 42))

    def test_threshold_cap_may_use_fewer_than_maximum(self):
        self.assertEqual(len(ThresholdCapPolicy(200, threshold=.95).select(self.batch, 40, 0, 7)), 40)
        self.assertEqual([x.id for x in ThresholdCapPolicy(200, threshold=.05).select(self.batch, 40, 0, 7)],
                         list(range(10)))
        self.assertEqual(ThresholdCapPolicy(200, threshold=0).select(self.batch, 40, 0, 7), [])

    def test_rejects_bad_batches_and_budgets(self):
        policy = MixedAuditPolicy(200)
        with self.assertRaises(ValueError):
            policy.select(self.batch[:-1], 40, 4, 1)
        with self.assertRaises(ValueError):
            policy.select(self.batch, 200, 4, 1)
        with self.assertRaises(ValueError):
            policy.select(self.batch, 40, 41, 1)
        with self.assertRaises(ValueError):
            policy.select(self.batch[:199] + [self.batch[0]], 40, 4, 1)
        with self.assertRaises(ValueError):
            policy.select(self.batch[:199] + [Prediction(199, float("nan"))], 40, 4, 1)

    def test_selector_only_needs_id_and_confidence(self):
        @dataclass(frozen=True)
        class BlindPrediction:
            id: int
            confidence: float

        blind = [BlindPrediction(item.id, item.confidence) for item in self.batch]
        self.assertEqual(MixedAuditPolicy().select(blind, 40, 4, 3),
                         MixedAuditPolicy().select(self.batch, 40, 4, 3))


if __name__ == "__main__":
    unittest.main()
