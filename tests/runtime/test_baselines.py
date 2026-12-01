import unittest
import numpy as np

from src.contracts import Example, Prediction, TeacherResult
from src.baselines import BaselineRun, break_even, run_baseline, score_run
from src.baselines.__main__ import RecordedTeacher
from src.baselines.decider import StrandsDecider, TREC_CRITERIA


class Teacher:
    def __init__(self, annotations):
        self.annotations = annotations
        self.calls = []

    def query(self, examples):
        self.calls.extend(example.id for example in examples)
        return [TeacherResult(example.id, self.annotations[example.id], 10, 1, 1.0, 20)
                for example in examples]


class Student:
    def __init__(self, confidence=0.5):
        self.fits = []
        self.usage_records = []
        self.confidence = confidence

    def fit(self, examples):
        self.fits.append([(example.id, label) for example, label in examples])
        self.usage_records.append({"operation": "student_train", "cost": 2,
                                   "deployment_cost": 2, "wall_ms": 1})
        return f"v{len(self.fits)}"

    def predict(self, examples):
        self.usage_records.append({"operation": "student_predict", "cost": 0.3,
                                   "deployment_cost": 0.3, "wall_ms": 1})
        return [Prediction(example.id, "A", self.confidence,
                           {"A": self.confidence, "B": 1 - self.confidence}, f"v{len(self.fits)}")
                for example in examples]


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.extend(texts)
        return np.asarray([[1, 0] if text.startswith("alpha") else [0, 1] for text in texts], dtype=float)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.warmup = [Example("w1", "alpha"), Example("w2", "beta")]
        self.stream = [Example("s1", "alpha"), Example("s2", "alpha new"), Example("s3", "beta")]
        self.annotations = {"w1": "A", "w2": "B", "s1": "A", "s2": "B", "s3": "B"}

    def run_method(self, method, **kw):
        return run_baseline(method, warmup=self.warmup, stream=self.stream, labels=("A", "B"), **kw)

    def test_exact_cache_queries_only_sequential_misses(self):
        teacher = Teacher(self.annotations)
        result = self.run_method("exact_cache", teacher=teacher)
        self.assertEqual(teacher.calls, ["w1", "w2", "s2"])
        self.assertEqual([row["returned_label"] for row in result.events], ["A", "B", "A", "B", "B"])
        second = self.run_method("exact_cache", teacher=Teacher(self.annotations))
        self.assertEqual(second.events[0]["reason"], "cache_miss")

    def test_semantic_cache_does_not_prefill_future_labels(self):
        teacher = Teacher(self.annotations)
        result = self.run_method("semantic_cache", teacher=teacher, encoder=Encoder(), semantic_threshold=0.9)
        self.assertEqual(teacher.calls, ["w1", "w2"])
        # s2's teacher annotation is B, but a semantic hit must use past A.
        self.assertEqual(result.events[3]["returned_label"], "A")
        self.assertFalse(result.events[3]["teacher_queried"])

    def test_semantic_zero_vectors_never_make_false_cache_hits(self):
        class ZeroEncoder:
            def encode(self, texts):
                return np.zeros((len(texts), 2))
        teacher = Teacher(self.annotations)
        result = self.run_method("semantic_cache", teacher=teacher, encoder=ZeroEncoder(), semantic_threshold=-1)
        self.assertEqual(len(teacher.calls), 5)
        self.assertTrue(all(event["teacher_queried"] for event in result.events))

    def test_fixed_student_trains_once_and_never_queries_stream(self):
        teacher, student = Teacher(self.annotations), Student()
        result = self.run_method("fixed_student", teacher=teacher, student=student)
        self.assertEqual(teacher.calls, ["w1", "w2"])
        self.assertEqual(student.fits, [[("w1", "A"), ("w2", "B")]])
        self.assertTrue(all(row["model_version_before_query"] == "v1" for row in result.events[2:]))

    def test_cascade_saves_prediction_then_trains_on_released_labels(self):
        teacher, student = Teacher(self.annotations), Student()
        result = self.run_method("threshold_cascade", teacher=teacher, student=student, retrain_every=1)
        self.assertEqual([row["model_version_before_query"] for row in result.events[2:]], ["v1", "v2", "v3"])
        self.assertEqual(student.fits[1], [("w1", "A"), ("w2", "B"), ("s1", "A")])
        self.assertEqual(len(student.fits), 3)  # no useless fit after final request
        self.assertEqual(result.events[3]["student_label_before_query"], "A")
        self.assertEqual(result.events[3]["returned_label"], "B")

    def test_inclusive_timers_do_not_double_charge_components(self):
        run = self.run_method("fixed_student", teacher=Teacher(self.annotations), student=Student(), hourly_compute_cost=99)
        summary = score_run(run, self.annotations)
        self.assertAlmostEqual(summary["deployment_cost"], 2 + 2 + 3 * 0.3)
        self.assertAlmostEqual(run.events[-1]["cumulative_deployment_cost"], summary["deployment_cost"])
        self.assertAlmostEqual(summary["cost_by_phase"]["warmup"], 4)

    def test_score_uses_ground_truth_separately_from_teacher(self):
        run = self.run_method("always_teacher", teacher=Teacher(self.annotations))
        truth = dict(self.annotations, s2="A")
        summary = score_run(run, truth)
        self.assertAlmostEqual(summary["returned_accuracy"], 2 / 3)
        self.assertIsNone(summary["bypass_error_rate"])
        self.assertEqual(summary["scored_count"], 3)
        self.assertEqual(summary["total_teacher_calls"], 5)

    def test_duplicate_ids_and_missing_truth_rejected(self):
        with self.assertRaises(ValueError):
            run_baseline("always_teacher", warmup=self.warmup, stream=[self.warmup[0]],
                         labels=("A", "B"), teacher=Teacher(self.annotations))
        run = self.run_method("always_teacher", teacher=Teacher(self.annotations))
        with self.assertRaises(ValueError):
            score_run(run, {})

    def test_break_even_distinguishes_transient_and_sustained(self):
        def events(costs):
            return [{"id": str(i), "phase": "warmup" if i == 0 else "stream", "cumulative_deployment_cost": cost}
                    for i, cost in enumerate(costs)]
        candidate = BaselineRun("threshold_cascade", events([1.5, 1.9, 4, 4]), [])
        reference = BaselineRun("always_teacher", events([1, 2, 3, 4]), [])
        values = break_even(candidate, reference)
        self.assertEqual(values["first_cheaper_request"], 2)
        self.assertIsNone(values["sustained_cheaper_request_in_observed_horizon"])
        reference.events[1]["id"] = "changed"
        with self.assertRaises(ValueError):
            break_even(candidate, reference)

    def test_recorded_teacher_rejects_truth_column(self):
        with self.assertRaises(ValueError):
            RecordedTeacher([{"id": "1", "label": "A"}])
        teacher = RecordedTeacher([{"id": "1", "text": "example", "teacher_label": "A"}])
        self.assertEqual(teacher.released_ids, set())
        teacher.query([Example("1", "example")])
        self.assertEqual(teacher.released_ids, {"1"})

    def test_decider_native_request_and_max_probability_contract(self):
        class Engine:
            def evaluate(self, request):
                self.request = request
                return {"answers": {"category": {"type": "choice", "choice": "NUM", "confidence": 0.64,
                        "probabilities": {key: 0.7 if key == "NUM" else 0.06 for key in TREC_CRITERIA}}},
                        "usage": {"input_tokens": 123, "output_tokens": 1}}
        engine = Engine()
        decider = StrandsDecider(engine=engine, request_factory=lambda payload: payload)
        pred = decider.predict([Example("n", "How many legs?")])[0]
        self.assertEqual(engine.request["questions"]["category"]["type"], "choice")
        self.assertEqual(set(engine.request["questions"]["category"]["criteria"]), set(TREC_CRITERIA))
        self.assertEqual(pred.confidence, 0.7)
        self.assertEqual(decider.usage_records[-1]["native_confidence"], 0.64)

    def test_decider_accepts_official_four_decimal_rounding(self):
        class Engine:
            def evaluate(self, request):
                return {"answers": {"category": {"type": "choice", "choice": "NUM", "confidence": 0.0,
                        "probabilities": {key: 0.1667 for key in TREC_CRITERIA}}}}
        model = StrandsDecider(engine=Engine(), request_factory=lambda payload: payload)
        prediction = model.predict([Example("n", "How many?")])[0]
        self.assertEqual(prediction.label, "NUM")  # preserve SDK tie choice
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1)
        self.assertAlmostEqual(prediction.confidence, 1 / 6)


if __name__ == "__main__":
    unittest.main()
