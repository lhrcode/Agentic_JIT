"""Embedding cache behavior and opt-in real frozen MiniLM validation."""

import json
import os
import tempfile
import time
import unittest

import numpy as np

from src.contracts import Example
from src.student import (BGEEncoder, CachedEncoder, FrozenLogisticStudent, HashingEncoder,
                         MiniLMEncoder, MINILM_REVISION)
from src.student.usage import usage_record


class EmbeddingTests(unittest.TestCase):
    def test_bge_has_distinct_pinned_encoder_identity(self):
        mini = MiniLMEncoder(local_files_only=True)
        bge = BGEEncoder(local_files_only=True)
        self.assertEqual(mini.dimension, bge.dimension)
        self.assertNotEqual(mini.fingerprint, bge.fingerprint)
        self.assertEqual(bge.pooling, "first-token-cls")

    def test_cached_subset_charges_full_setup_and_original_cold_io(self):
        class StartupEncoder(HashingEncoder):
            def __init__(self):
                super().__init__(compute_cost_per_hour=1)
                self.initialization_ms = 0.0

            def encode(self, texts):
                start = time.perf_counter()
                setup_ms = 0.0
                if not self.initialization_ms:
                    time.sleep(0.002)
                    setup_ms = self.initialization_ms = (time.perf_counter() - start) * 1000
                result = super().encode(texts)
                record = self.usage_records[-1]
                self.usage_records[-1] = usage_record("embedding", len(texts), record.wall_ms + setup_ms,
                                                     record.compute_ms, record.compute_ms,
                                                     rate=1, setup_ms=setup_ms, computed_items=len(texts))
                return result

        with tempfile.TemporaryDirectory() as tmp:
            initial = CachedEncoder(StartupEncoder(), tmp)
            initial.encode(["one", "two", "three", "four"])
            cold = initial.usage_records[-1]
            replay = CachedEncoder(StartupEncoder(), tmp)
            replay.encode(["four"])
            reused = replay.usage_records[-1]
            self.assertEqual(reused.setup_ms, 0)
            self.assertEqual(reused.compute_ms, 0)
            self.assertEqual(reused.deployment_setup_ms, cold.deployment_setup_ms)
            self.assertGreater(reused.deployment_setup_ms, 0)
            self.assertAlmostEqual(reused.deployment_compute_ms, cold.deployment_compute_ms / 4)
            self.assertAlmostEqual(reused.deployment_overhead_ms, cold.deployment_overhead_ms / 4)
            replay.encode(["four"])
            self.assertEqual(replay.usage_records[-1].deployment_setup_ms, 0)
            self.assertEqual(replay.usage_records[-1].deployment_compute_ms, 0)
            self.assertEqual(replay.usage_records[-1].deployment_overhead_ms, replay.usage_records[-1].overhead_ms)

    def test_hashing_deterministic_unicode_empty_and_shape(self):
        texts = ["football team", "Football TEAM", "中文 账单", "", "   "]
        a = HashingEncoder().encode(texts)
        np.testing.assert_array_equal(a, HashingEncoder().encode(texts))
        np.testing.assert_array_equal(a[0], a[1])
        self.assertEqual(a.shape, (5, 384))
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-6)
        self.assertEqual(HashingEncoder().encode([]).shape, (0, 384))
        for bad in ["not a list", [None], [3]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                HashingEncoder().encode(bad)

    def test_disk_reuse_duplicate_text_and_deployment_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = HashingEncoder(compute_cost_per_hour=2)
            first = CachedEncoder(base, tmp)
            expected = first.encode(["same", "different", "same"])
            self.assertEqual(first.usage_records[-1].computed_items, 2)
            self.assertEqual(first.usage_records[-1].cache_hits, 1)
            self.assertGreater(first.usage_records[-1].deployment_cost, 0)
            self.assertEqual(len(base.usage_records), 1)
            first.encode(["same"])
            self.assertEqual(first.usage_records[-1].computed_items, 0)
            self.assertEqual(first.usage_records[-1].deployment_compute_ms, 0)
            reused = CachedEncoder(HashingEncoder(compute_cost_per_hour=2), tmp)
            np.testing.assert_array_equal(reused.encode(["same", "different", "same"]), expected)
            row = reused.usage_records[-1]
            self.assertEqual(row.compute_ms, 0)
            self.assertAlmostEqual(row.cost, row.overhead_ms * 2 / 3_600_000)
            self.assertAlmostEqual(row.deployment_compute_ms, first.usage_records[0].deployment_compute_ms)
            self.assertEqual(row.cache_hits, 3)
            other = CachedEncoder(HashingEncoder(dimension=64), tmp)
            self.assertEqual(other.encode(["same"]).shape, (1, 64))
            self.assertEqual(other.usage_records[-1].computed_items, 1)

    def test_cache_rejects_corrupt_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder = CachedEncoder(HashingEncoder(), tmp)
            encoder.encode(["test"])
            path = next(encoder.cache_dir.rglob("*.json"))
            payload = json.loads(path.read_text())
            payload["vector"] = [1, 2]
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                encoder.encode(["test"])

    def test_legacy_cache_without_cost_profile_is_refreshed(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder = CachedEncoder(HashingEncoder(), tmp)
            encoder.encode(["test"])
            path = next(path for path in encoder.cache_dir.rglob("*.json") if path.parent.name != "_profiles")
            payload = json.loads(path.read_text())
            payload["schema_version"] = 1
            path.write_text(json.dumps(payload))
            encoder.encode(["test"])
            self.assertEqual(encoder.usage_records[-1].computed_items, 1)
            self.assertGreater(encoder.usage_records[-1].deployment_compute_ms, 0)

    def test_immutable_revision_and_configuration(self):
        self.assertEqual(len(MINILM_REVISION), 40)
        for config in [{"revision": "main"}, {"max_length": 257}, {"max_length": 0},
                       {"batch_size": 0}, {"compute_cost_per_hour": float("inf")}]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                MiniLMEncoder(**config)
        self.assertNotEqual(MiniLMEncoder().fingerprint, MiniLMEncoder(max_length=128).fingerprint)
        self.assertEqual(MiniLMEncoder(local_files_only=True).encode([]).shape, (0, 384))

    @unittest.skipUnless(os.environ.get("JIT_TEST_MINILM") == "1", "set JIT_TEST_MINILM=1 for cached model CPU smoke")
    def test_real_minilm_is_frozen_normalized_and_semantic(self):
        encoder = MiniLMEncoder(local_files_only=True, device="cpu", batch_size=2)
        vectors = encoder.encode(["A dog is running through the park.",
                                  "A puppy runs outdoors in a park.",
                                  "The company announced its quarterly revenue."])
        self.assertEqual(vectors.shape, (3, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        self.assertGreater(float(vectors[0] @ vectors[1]), float(vectors[0] @ vectors[2]))
        self.assertFalse(encoder._model.training)
        self.assertFalse(any(parameter.requires_grad for parameter in encoder._model.parameters()))
        np.testing.assert_allclose(encoder.encode(["A dog is running through the park."])[0], vectors[0], atol=1e-6)
        student = FrozenLogisticStudent(encoder, labels=("sports", "business"))
        version = student.fit([(Example("a", "The football team won the match."), "sports"),
                               (Example("b", "The hockey player scored a goal."), "sports"),
                               (Example("c", "Stock prices rose after the earnings report."), "business"),
                               (Example("d", "The company increased its quarterly profit."), "business")])
        predictions = student.predict([Example("q", "The soccer player scored the winning goal.")])
        self.assertEqual(predictions[0].model_version, version)
        self.assertEqual(predictions[0].label, "sports")
        self.assertAlmostEqual(sum(predictions[0].probabilities.values()), 1)


if __name__ == "__main__":
    unittest.main()
