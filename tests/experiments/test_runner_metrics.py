import unittest
from math import nan
from dataclasses import dataclass

from src.evaluation import evaluate, risk_coverage
from src.policies import MixedAuditPolicy, ThresholdCapPolicy
from src.runner import BatchConfig, run_experiment


@dataclass(frozen=True)
class Example:
    id: int
    text: str


@dataclass(frozen=True)
class Prediction:
    id: int
    label: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str


@dataclass(frozen=True)
class TeacherResult:
    id: int
    teacher_label: str
    input_tokens: int = 10
    output_tokens: int = 1
    cost: float = 0.01
    latency_ms: float = 100.0
    status: str = "ok"


class MockTeacher:
    def __init__(self, labels):
        self.labels = labels
        self.queried = []

    def query(self, examples):
        self.queried.append(tuple(item.id for item in examples))
        return [TeacherResult(item.id, self.labels[item.id]) for item in examples]


class MockStudent:
    def __init__(self):
        self.training_ids = []
        self.version = None

    def fit(self, labeled_examples):
        self.training_ids.append(tuple(item.id for item, _ in labeled_examples))
        self.version = f"v{len(self.training_ids)}"
        return self.version

    def predict(self, examples):
        confidence = {2: .55, 3: .95, 4: .65, 5: .85}
        return [Prediction(item.id, "ham", confidence[item.id],
                           {"ham": confidence[item.id], "spam": 1 - confidence[item.id]},
                           self.version) for item in examples]


class RunnerMetricsTests(unittest.TestCase):
    def setUp(self):
        self.truth = {0: "ham", 1: "spam", 2: "spam", 3: "ham", 4: "ham", 5: "spam"}
        self.examples = [Example(i, f"text-{i}") for i in range(6)]
        self.students = []
        self.teachers = []

    def student_factory(self):
        student = MockStudent()
        self.students.append(student)
        return student

    def teacher_factory(self):
        teacher = MockTeacher(self.truth)
        self.teachers.append(teacher)
        return teacher

    def experiment(self):
        return run_experiment(
            self.examples,
            config=BatchConfig("small-run", seed=7, warmup_size=2, batch_size=2,
                               query_budget=1, audit_count=1),
            student_factory=self.student_factory,
            teacher_factory=self.teacher_factory,
            policy=MixedAuditPolicy(expected_batch_size=2),
        )

    def test_query_then_retrain_and_scoring(self):
        result = self.experiment()
        self.assertEqual(self.teachers[0].queried, [(0, 1), (3,), (5,)])
        self.assertEqual(self.students[0].training_ids, [(0, 1), (0, 1, 3), (0, 1, 3, 5)])
        self.assertEqual([event.model_version for event in result.events[2:]],
                         ["v1", "v1", "v2", "v2"])
        self.assertEqual([event.query_reason for event in result.events[2:]],
                         [None, "audit", None, "audit"])
        self.assertEqual([event.label_available_at for event in result.events[2:]],
                         [None, 1, None, 2])
        summary = evaluate(result, self.truth)
        self.assertEqual(summary["stream_queries"], 2)
        self.assertEqual(summary["warmup_queries"], 2)
        self.assertEqual(summary["student_accuracy_before_feedback"], .5)
        self.assertEqual(summary["returned_accuracy"], .75)
        self.assertEqual(summary["bypass_count"], 2)
        self.assertEqual(summary["bypass_errors"], 1)
        self.assertEqual(summary["bypass_error_rate"], .5)
        self.assertEqual(summary["audit_student_errors"], 1)
        self.assertEqual(summary["audit_teacher_disagreements"], 1)
        self.assertAlmostEqual(summary["student_ece"], .45)
        self.assertAlmostEqual(summary["teacher_cost_including_warmup"], .04)
        self.assertEqual(summary["student_accuracy_by_batch"], {1: .5, 2: .5})
        self.assertEqual(risk_coverage(result.events, self.truth)[-1]["risk"], .5)
        self.assertEqual([timing.batch for timing in result.batch_timings], [0, 1, 2])
        self.assertTrue(all(timing.total_replay_wall_ms >= 0 for timing in result.batch_timings))

    def test_replay_creates_fresh_state(self):
        first, second = self.experiment(), self.experiment()
        self.assertEqual(first.events, second.events)
        self.assertIsNot(self.students[0], self.students[1])
        self.assertIsNot(self.teachers[0], self.teachers[1])

    def test_retraining_can_wait_for_released_feedback(self):
        observed = []

        def decide(batch, events, pending, remaining):
            observed.append((batch, tuple((e.example_id, e.teacher_label) for e in events),
                             pending, remaining))
            return remaining == 0

        result = run_experiment(
            self.examples, config=BatchConfig("delayed", 7, 2, 2, 1, 1),
            student_factory=self.student_factory, teacher_factory=self.teacher_factory,
            policy=MixedAuditPolicy(expected_batch_size=2), retrain_decider=decide)
        self.assertEqual(observed, [
            (1, ((2, None), (3, "ham")), 1, 1),
            (2, ((4, None), (5, "spam")), 2, 0),
        ])
        self.assertEqual(self.students[-1].training_ids, [(0, 1), (0, 1, 3, 5)])
        self.assertEqual([e.model_version for e in result.events[2:]], ["v1"] * 4)
        self.assertEqual([e.after_batch for e in result.training_events], [0, 2])
        self.assertEqual(result.batch_timings[1].fit_ms, 0)

    def test_retraining_decider_must_return_boolean(self):
        with self.assertRaisesRegex(ValueError, "must return a boolean"):
            run_experiment(
                self.examples, config=BatchConfig("invalid-trigger", 7, 2, 2, 1, 1),
                student_factory=self.student_factory, teacher_factory=self.teacher_factory,
                policy=MixedAuditPolicy(expected_batch_size=2),
                retrain_decider=lambda *_: 1)

    def test_threshold_cap_allows_zero_teacher_queries_in_a_batch(self):
        result = run_experiment(
            self.examples, config=BatchConfig("cap", 7, 2, 2, 1),
            student_factory=self.student_factory,
            teacher_factory=self.teacher_factory,
            policy=ThresholdCapPolicy(2, threshold=.6))
        self.assertEqual(self.teachers[-1].queried, [(0, 1), (2,)])
        self.assertEqual(self.students[-1].training_ids,
                         [(0, 1), (0, 1, 2), (0, 1, 2)])
        self.assertEqual(evaluate(result, self.truth)["stream_queries"], 1)

    def test_evaluation_labels_are_not_in_runner_interface(self):
        result = self.experiment()
        with self.assertRaises(ValueError):
            evaluate(result, {0: "ham"})
        with self.assertRaises(ValueError):
            run_experiment(self.examples[:-1], config=result.config,
                           student_factory=self.student_factory,
                           teacher_factory=self.teacher_factory,
                           policy=MixedAuditPolicy())

    def test_invalid_student_prediction_never_reaches_teacher(self):
        class InvalidStudent(MockStudent):
            def predict(self, examples):
                predictions = super().predict(examples)
                first = predictions[0]
                predictions[0] = Prediction(first.id, first.label, first.confidence,
                                            {"ham": .8, "spam": .4}, first.model_version)
                return predictions

        with self.assertRaisesRegex(ValueError, "invalid student prediction"):
            run_experiment(self.examples,
                           config=BatchConfig("bad", 7, 2, 2, 1),
                           student_factory=InvalidStudent,
                           teacher_factory=self.teacher_factory,
                           policy=MixedAuditPolicy(expected_batch_size=2))
        self.assertEqual(self.teachers[-1].queried, [(0, 1)])

    def test_nonfinite_teacher_usage_is_rejected(self):
        class BadTeacher(MockTeacher):
            def query(self, examples):
                self.queried.append(tuple(item.id for item in examples))
                return [TeacherResult(item.id, self.labels[item.id], cost=nan) for item in examples]

        with self.assertRaisesRegex(ValueError, "teacher usage"):
            run_experiment(self.examples,
                           config=BatchConfig("bad", 7, 2, 2, 1),
                           student_factory=self.student_factory,
                           teacher_factory=lambda: BadTeacher(self.truth),
                           policy=MixedAuditPolicy(expected_batch_size=2))


if __name__ == "__main__":
    unittest.main()
