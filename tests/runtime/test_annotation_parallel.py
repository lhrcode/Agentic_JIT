"""Global-cap, resume and publication checks with fake transports only."""

import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from examples.annotate_parallel import ParallelAnnotationError, main, run_parallel
from src.contracts import Example
from src.teacher import AnnotationStore, BudgetExceeded, BudgetLimits, DeepSeekTeacher, ReplayTeacher, TeacherConfig


def response(label="LOC", model="deepseek-flash"):
    return {"model": model, "id": "fake-response", "system_fingerprint": "fake",
            "choices": [{"message": {"content": label}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 0,
                      "prompt_cache_miss_tokens": 100, "completion_tokens": 2}}


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = Path(self.temp.name) / "teacher"
        self.inputs = [Example(str(i), f"Where is place {i}?") for i in range(20)]
        self.call_lock = threading.Lock()
        self.calls = 0

    def fake(self, payload, key, timeout):
        with self.call_lock:
            self.calls += 1
        return response()

    def run_campaign(self, inputs=None, **kwargs):
        return run_parallel(inputs or self.inputs, self.cache, api_key="fake-no-credentials",
                            transport=kwargs.pop("transport", self.fake),
                            limits=kwargs.pop("limits", BudgetLimits(100, 1.0)), **kwargs)

    def test_deduplicates_inputs_and_reuses_canonical_pilot(self):
        DeepSeekTeacher(self.cache, limits=BudgetLimits(100, 1.0), api_key="fake", transport=self.fake).query(self.inputs[:1])
        inputs = self.inputs + [Example("renamed", self.inputs[0].text)]
        report = self.run_campaign(inputs, workers=4)
        self.assertTrue(report["published"])
        self.assertEqual(report["unique_inputs"], 20)
        self.assertEqual(self.calls, 20)
        self.assertEqual(len(ReplayTeacher(self.cache).query(self.inputs)), 20)
        events = AnnotationStore(self.cache).events
        self.assertEqual(len(events), 40)
        self.assertEqual(len({(x["kind"], x["attempt_id"]) for x in events}), 40)

    def test_completed_resume_does_not_charge_or_duplicate_events(self):
        first = self.run_campaign(workers=3)
        second = self.run_campaign(list(reversed(self.inputs)), workers=8)
        self.assertEqual(self.calls, 20)
        self.assertEqual(second["summary"]["paid_request_attempts"], 20)
        self.assertEqual(first["canonical_ledger_sha256"], second["canonical_ledger_sha256"])

    def test_partial_call_cap_resume_counts_all_previous_shards(self):
        with self.assertRaises(ParallelAnnotationError) as caught:
            self.run_campaign(workers=4, limits=BudgetLimits(3, 1.0))
        self.assertEqual(self.calls, 3)
        self.assertEqual(caught.exception.report["summary"]["paid_request_attempts"], 3)
        self.assertFalse((self.cache / "ledger.jsonl").exists())
        report = self.run_campaign(workers=5, limits=BudgetLimits(20, 1.0))
        self.assertTrue(report["published"])
        self.assertEqual(self.calls, 20)
        self.assertEqual(report["summary"]["paid_request_attempts"], 20)

    def test_caps_include_existing_canonical_calls(self):
        DeepSeekTeacher(self.cache, limits=BudgetLimits(100, 1.0), api_key="fake", transport=self.fake).query(
            [Example("pilot", "Where is unrelated pilot?")])
        original = (self.cache / "ledger.jsonl").read_bytes()
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign(workers=3, limits=BudgetLimits(3, 1.0))
        self.assertEqual(self.calls, 3)
        self.assertEqual((self.cache / "ledger.jsonl").read_bytes(), original)

    def test_dollar_cap_reserves_globally_before_calls(self):
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign(workers=12, limits=BudgetLimits(100, .000001))
        self.assertEqual(self.calls, 0)

    def test_unknown_billing_blocks_resume_without_any_new_calls(self):
        def broken(payload, key, timeout):
            with self.call_lock:
                self.calls += 1
            raise TimeoutError("fake timeout")
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign(workers=1, transport=broken)
        count = self.calls
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign(workers=8)
        self.assertEqual(self.calls, count)
        self.assertFalse((self.cache / "ledger.jsonl").exists())

    def test_known_invalid_retry_is_preserved_and_counted(self):
        def retry(payload, key, timeout):
            with self.call_lock:
                self.calls += 1
                count = self.calls
            return response("bad" if count == 1 else "LOC")
        report = self.run_campaign(self.inputs[:1], workers=1, transport=retry)
        self.assertEqual(report["summary"]["paid_request_attempts"], 2)
        self.assertEqual(ReplayTeacher(self.cache).query(self.inputs[:1])[0].input_tokens, 200)

    def test_failures_stop_queues_after_inflight_requests(self):
        active, high_water = 0, 0
        entered = threading.Barrier(4)
        def slow(payload, key, timeout):
            nonlocal active, high_water
            with self.call_lock:
                self.calls += 1
                number = self.calls
                active += 1
                high_water = max(high_water, active)
            try:
                entered.wait(timeout=2)
                if number == 1:
                    raise TimeoutError("fake")
                time.sleep(.02)
                return response()
            finally:
                with self.call_lock:
                    active -= 1
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign(workers=4, transport=slow)
        self.assertLessEqual(high_water, 4)
        self.assertLessEqual(self.calls, 4)

    def test_canonical_lock_prevents_other_writer_during_transport(self):
        def locked(payload, key, timeout):
            with self.assertRaises(Exception):
                with AnnotationStore(self.cache).writer():
                    self.fail("canonical lock was not held")
            return self.fake(payload, key, timeout)
        self.run_campaign(self.inputs[:1], transport=locked)

    def test_changed_input_identity_is_blocked(self):
        self.run_campaign()
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign([Example("different", "Who is someone?")])
        self.assertEqual(self.calls, 20)

    def test_explicit_cross_shard_model_conflict_never_publishes(self):
        def different(payload, key, timeout):
            with self.call_lock:
                self.calls += 1
                n = self.calls
            return response(model="DeepSeek-V4-Flash-0731" if n == 1 else "DeepSeek-V4.1-Flash-1017")
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign(workers=2, transport=different)
        self.assertFalse((self.cache / "ledger.jsonl").exists())
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign()

    def test_lifetime_caps_cannot_be_reset_on_resume(self):
        self.run_campaign()
        with self.assertRaises(BudgetExceeded):
            self.run_campaign(limits=BudgetLimits(1, 1.0))
        self.assertEqual(self.calls, 20)

    def test_nonzero_dollar_cap_and_resume_preserve_all_charges(self):
        with self.assertRaises(ParallelAnnotationError) as caught:
            self.run_campaign(workers=8, limits=BudgetLimits(100, .0007))
        count = self.calls
        self.assertGreater(count, 0)
        self.assertLess(count, 20)
        self.assertLessEqual(caught.exception.report["summary"]["budget_charge_usd"], .0007)
        report = self.run_campaign(workers=2)
        self.assertEqual(self.calls, 20)
        self.assertEqual(report["summary"]["paid_request_attempts"], 20)

    def test_publication_failure_leaves_shards_and_resume_makes_no_calls(self):
        original_replace = os.replace
        def fail_canonical(source, destination):
            if Path(destination) == self.cache / "ledger.jsonl":
                raise OSError("simulated publication failure")
            return original_replace(source, destination)
        with patch("examples.annotate_parallel.os.replace", side_effect=fail_canonical):
            with self.assertRaises(ParallelAnnotationError):
                self.run_campaign(workers=3)
        self.assertEqual(self.calls, 20)
        self.assertFalse((self.cache / "ledger.jsonl").exists())
        report = self.run_campaign(workers=4)
        self.assertTrue(report["published"])
        self.assertEqual(self.calls, 20)

    def test_resume_after_publication_before_manifest_commit_is_idempotent(self):
        first = self.run_campaign(workers=2)
        manifest_path = self.cache / "parallel" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "running"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        second = self.run_campaign(workers=6)
        self.assertEqual(self.calls, 20)
        self.assertEqual(first["canonical_ledger_sha256"], second["canonical_ledger_sha256"])

    def test_unfinished_shard_attempt_blocks_all_new_requests(self):
        key = TeacherConfig().key(self.inputs[0].text)
        shard = self.cache / "parallel" / f"shard-{int(key[:16], 16) % 64:03d}"
        AnnotationStore(shard).append({"kind": "start", "attempt_id": "interrupted", "cache_key": key,
                                       "reserved_usd": .0005})
        with self.assertRaises(ParallelAnnotationError):
            self.run_campaign()
        self.assertEqual(self.calls, 0)

    def test_worker_limit_and_paid_opt_in(self):
        with self.assertRaises(ValueError):
            self.run_campaign(workers=25)
        with patch("src.teacher.deepseek._http_transport", side_effect=AssertionError("network forbidden")):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--input", "unused", "--cache", str(self.cache),
                                       "--max-calls", "10", "--max-dollars", "1"]), 2)
        self.assertEqual(self.calls, 0)


if __name__ == "__main__":
    unittest.main()
