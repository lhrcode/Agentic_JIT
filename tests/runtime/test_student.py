"""Student contract, numerical behavior, provenance boundaries and persistence."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from src.contracts import Example
from src.student import CachedEncoder, FrozenLogisticStudent, HashingEncoder, ValidationSelectedStudent, student_factory


def training_pairs():
    return [(Example("a", "football team wins sports match"), "sports"),
            (Example("b", "hockey team scores goal"), "sports"),
            (Example("c", "stock market shares company profit"), "business"),
            (Example("d", "company reports business earnings"), "business")]


class StudentTests(unittest.TestCase):
    def make_student(self, **kwargs):
        return FrozenLogisticStudent(HashingEncoder(), labels=("sports", "business", "science"), **kwargs)

    def test_probabilities_match_sklearn_binary(self):
        pairs = training_pairs()
        encoder = HashingEncoder()
        student = FrozenLogisticStudent(encoder, labels=("sports", "business", "science"), seed=7)
        version = student.fit(pairs)
        test = [Example("q", "football match goal")]
        prediction = student.predict(test)[0]
        expected = LogisticRegression(C=1.0, solver="lbfgs", random_state=7, max_iter=1000, tol=1e-5)
        expected.fit(encoder.encode([item.text for item, _ in pairs]), [label for _, label in pairs])
        probs = expected.predict_proba(encoder.encode([test[0].text]))[0]
        np.testing.assert_allclose([prediction.probabilities[str(k)] for k in expected.classes_], probs)
        self.assertEqual(prediction.probabilities["science"], 0.0)
        self.assertEqual(prediction.model_version, version)
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1)
        self.assertEqual(prediction.confidence, max(prediction.probabilities.values()))
        self.assertEqual(prediction.confidence, prediction.probabilities[prediction.label])

    def test_multiclass_probabilities_match_sklearn(self):
        pairs = training_pairs() + [(Example("e", "science laboratory research experiment"), "science"),
                                    (Example("f", "scientist studies physics research"), "science")]
        student = self.make_student()
        student.fit(pairs)
        test = [Example("q", "science physics laboratory")]
        expected = LogisticRegression(C=1.0, solver="lbfgs", random_state=0, max_iter=1000, tol=1e-5)
        expected.fit(student.encoder.encode([item.text for item, _ in pairs]), [label for _, label in pairs])
        prediction = student.predict(test)[0]
        np.testing.assert_allclose(list(prediction.probabilities.values()),
                                   expected.predict_proba(student.encoder.encode([test[0].text]))[0])

    def test_balanced_head_matches_sklearn_and_survives_checkpoint(self):
        pairs = training_pairs() + [(Example("e", "sports team game"), "sports"),
                                    (Example("f", "sports football goal"), "sports")]
        student = self.make_student(class_weight="balanced")
        student.fit(pairs)
        probe = Example("q", "company team profit")
        expected = LogisticRegression(C=1.0, solver="lbfgs", random_state=0,
                                      class_weight="balanced", max_iter=1000, tol=1e-5)
        expected.fit(student.encoder.encode([item.text for item, _ in pairs]),
                     [label for _, label in pairs])
        actual = student.predict([probe])[0].probabilities
        wanted = expected.predict_proba(student.encoder.encode([probe.text]))[0]
        np.testing.assert_allclose([actual[str(label)] for label in expected.classes_], wanted)
        with tempfile.TemporaryDirectory() as tmp:
            restored = FrozenLogisticStudent.load(student.save(Path(tmp) / "balanced.json"),
                                                  encoder=HashingEncoder())
            self.assertEqual(restored.class_weight, "balanced")
            self.assertEqual(student.predict([probe]), restored.predict([probe]))

    def test_automatic_head_uses_independent_teacher_validation(self):
        pairs = training_pairs() + [(Example("e", "sports team game"), "sports"),
                                    (Example("f", "sports football goal"), "sports")]
        probe = Example("held-out", "company team profit")
        for teacher_label, winner in (("business", "balanced"), ("sports", "plain")):
            with self.subTest(teacher_label=teacher_label):
                student = ValidationSelectedStudent(HashingEncoder(), [(probe, teacher_label)],
                                                    labels=("business", "sports"))
                version = student.fit(pairs)
                self.assertEqual(student.selected_name, winner)
                self.assertEqual(student.predict([Example("new", probe.text)])[0].model_version, version)
                self.assertEqual(len(student.selection_trace), 1)
                self.assertEqual(len(student.usage_records), 10)
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    student.fit(pairs + [(probe, teacher_label)])

    def test_single_class_then_expansion(self):
        student = self.make_student()
        initial = training_pairs()[:1]
        old = student.fit(initial)
        self.assertEqual(student.training_mode, "constant-one-class")
        self.assertEqual(student.predict([Example("q", "anything")])[0].probabilities,
                         {"business": 0.0, "science": 0.0, "sports": 1.0})
        self.assertNotEqual(old, student.fit(training_pairs()))
        self.assertEqual(student.training_mode, "logistic-regression")

    def test_unfitted_and_empty_inputs(self):
        student = self.make_student()
        with self.assertRaises(NotFittedError):
            student.predict([])
        with self.assertRaises(NotFittedError):
            student.save("unused.json")
        with self.assertRaises(ValueError):
            student.fit([])
        student.fit(training_pairs())
        count = len(student.usage_records)
        self.assertEqual(student.predict([]), [])
        self.assertEqual(len(student.usage_records), count)

    def test_released_records_are_cumulative_and_immutable(self):
        student = self.make_student()
        pairs = training_pairs()
        version = student.fit(pairs)
        for bad in [pairs[:-1], [(Example("a", "changed text"), "sports")] + pairs[1:],
                    [(pairs[0][0], "business")] + pairs[1:], pairs + [pairs[0]]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                student.fit(bad)
        self.assertEqual(student.model_version, version)
        self.assertEqual(student.fit(list(reversed(pairs))), version)
        self.assertEqual(len(student.training_provenance), 4)

    def test_no_implicit_ground_truth_or_prediction_labels(self):
        class GuardedExample:
            id, text = "guard", "football"

            @property
            def label(self):
                raise AssertionError("student must not read an example label")

            @property
            def ground_truth(self):
                raise AssertionError("student must not read ground truth")

        student = self.make_student()
        student.fit([(GuardedExample(), "sports")])
        prediction = student.predict([Example("q", "football")])[0]
        with self.assertRaises(ValueError):
            student.fit([prediction])
        with self.assertRaises(ValueError):
            self.make_student().fit([(Example("q", "football"), "unknown")])

    def test_bad_examples_and_config(self):
        for config in [{"C": 0}, {"C": float("nan")}, {"seed": -1}, {"seed": True},
                       {"max_iter": 0}, {"tol": 0}, {"compute_cost_per_hour": -1},
                       {"class_weight": "invalid"}]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.make_student(**config)
        for labels in [[], "sports", ["sports", "sports"], [""]]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                FrozenLogisticStudent(HashingEncoder(), labels=labels)
        for item in [SimpleNamespace(id=1, text="x"), Example("", "x"), Example("x", None)]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.make_student().fit([(item, "sports")])
        student = self.make_student()
        student.fit(training_pairs())
        with self.assertRaises(ValueError):
            student.predict([Example("q", "a"), Example("q", "b")])

    def test_checkpoint_round_trip_and_identity(self):
        for pairs in [training_pairs(), training_pairs()[:1]]:
            with self.subTest(classes=len(set(label for _, label in pairs))), tempfile.TemporaryDirectory() as tmp:
                student = self.make_student()
                student.fit(pairs)
                path = student.save(Path(tmp) / "model.json")
                restored = FrozenLogisticStudent.load(path, encoder=HashingEncoder())
                items = [Example("q", "football wins")]
                self.assertEqual(student.predict(items), restored.predict(items))
                self.assertEqual(student.training_provenance, restored.training_provenance)
                self.assertEqual(student.fit(pairs), restored.fit(pairs))
                with self.assertRaises(ValueError):
                    FrozenLogisticStudent.load(path, encoder=HashingEncoder(dimension=64))
                saved = json.loads(path.read_text())
                saved["model"]["classes"] = ["tampered"]
                path.write_text(json.dumps(saved))
                with self.assertRaises(ValueError):
                    FrozenLogisticStudent.load(path, encoder=HashingEncoder())

    def test_append_only_exclusive_usage_and_factory(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory = student_factory(lambda: CachedEncoder(HashingEncoder(compute_cost_per_hour=1), tmp),
                                      labels=("business", "sports"), compute_cost_per_hour=2)
            one, two = factory(), factory()
            self.assertIsNot(one.encoder, two.encoder)
            one.fit(training_pairs())
            prefix = list(one.usage_records)
            one.predict([Example("q", "football wins")])
            self.assertEqual(one.usage_records[:len(prefix)], prefix)
            self.assertEqual([r.operation for r in one.usage_records],
                             ["embedding", "student_train", "embedding", "student_predict"])
            two.fit(training_pairs())
            self.assertEqual(two.usage_records[0].compute_ms, 0)
            self.assertGreater(two.usage_records[0].deployment_compute_ms, 0)
            self.assertIsNone(factory().model_version)
            for row in one.usage_records + two.usage_records:
                self.assertGreaterEqual(row.wall_ms, 0)
                self.assertGreaterEqual(row.cost, 0)
                self.assertGreaterEqual(row.deployment_cost, 0)

    def test_checkpoint_preserves_cache_deployment_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            student = FrozenLogisticStudent(CachedEncoder(HashingEncoder(), tmp))
            student.fit(training_pairs())
            path = student.save(Path(tmp) / "model.json")
            restored = FrozenLogisticStudent.load(path, encoder=CachedEncoder(HashingEncoder(), tmp))
            before = len(restored.usage_records)
            restored.fit(training_pairs())
            self.assertEqual(restored.usage_records[before].compute_ms, 0)
            self.assertEqual(restored.usage_records[before].deployment_compute_ms, 0)


if __name__ == "__main__":
    unittest.main()
