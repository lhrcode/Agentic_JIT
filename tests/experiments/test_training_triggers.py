import unittest
from types import SimpleNamespace

from src.runner.triggers import AuditDisagreementTrigger, PeriodicTrainingTrigger


def audit(prediction, teacher):
    return SimpleNamespace(query_reason="audit", prediction=prediction,
                           teacher_label=teacher)


class TrainingTriggerTests(unittest.TestCase):
    def test_periodic_skips_unused_final_fit(self):
        trigger = PeriodicTrainingTrigger(2)
        self.assertFalse(trigger(1, (), 30, 3))
        self.assertTrue(trigger(2, (), 60, 2))
        self.assertFalse(trigger(4, (), 60, 0))

    def test_random_audit_feedback_triggers_fit_and_resets(self):
        trigger = AuditDisagreementTrigger()
        self.assertTrue(trigger(1, (audit("a", "b"), audit("a", "b"),
                                    audit("a", "a")), 30, 3))
        self.assertFalse(trigger(2, (audit("a", "a"),) * 3, 30, 2))
        self.assertFalse(trigger(3, (audit("a", "a"),) * 3, 60, 1))
        self.assertFalse(trigger(4, (audit("a", "a"),) * 3, 90, 0))

    def test_max_wait_fits_even_without_audit_signal(self):
        trigger = AuditDisagreementTrigger()
        for batch in (1, 2):
            self.assertFalse(trigger(batch, (audit("a", "a"),) * 3,
                                     batch * 30, 4 - batch))
        self.assertTrue(trigger(3, (audit("a", "a"),) * 3, 90, 1))

    def test_selected_low_confidence_errors_do_not_bias_audit_trigger(self):
        trigger = AuditDisagreementTrigger()
        fallback_errors = [SimpleNamespace(query_reason="fallback", prediction="a",
                                           teacher_label="b") for _ in range(27)]
        clean_audits = [audit("a", "a") for _ in range(3)]
        self.assertFalse(trigger(1, fallback_errors + clean_audits, 30, 2))


if __name__ == "__main__":
    unittest.main()
