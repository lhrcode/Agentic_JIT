"""Teacher tests use injected transports only; never call DeepSeek."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.contracts import Example
from src.teacher import (
    AnnotationStore, BudgetExceeded, BudgetLimits, DeepSeekTeacher,
    ReplayTeacher, TeacherConfig, TeacherError, UnknownBillingError,
)
from src.teacher.__main__ import main, read_examples
from src.teacher.deepseek import _tier


def response(label="LOC", *, hit=20, miss=80, output=2, finish="stop"):
    return {
        "id": "response-test", "model": "deepseek-flash", "system_fingerprint": "fake-fingerprint",
        "choices": [{"message": {"content": label}, "finish_reason": finish}],
        "usage": {"prompt_tokens": hit + miss, "prompt_cache_hit_tokens": hit,
                  "prompt_cache_miss_tokens": miss, "completion_tokens": output},
    }


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name) / "cache"
        self.example = Example("item-1", "Where is Paris?")
        self.calls = []

    def teacher(self, responses=None, **kwargs):
        queue = iter(responses or [response()])

        def transport(payload, key, timeout):
            self.calls.append(payload)
            value = next(queue)
            if isinstance(value, Exception):
                raise value
            return value

        return DeepSeekTeacher(self.cache, api_key="fake-never-sent", transport=transport,
                               limits=kwargs.pop("limits", BudgetLimits(20, 1.0)), **kwargs)

    def test_closed_set_prompt_disables_thinking_and_omits_tools(self):
        teacher = self.teacher()
        result = teacher.query([self.example])[0]
        self.assertEqual(result.teacher_label, "LOC")
        payload = self.calls[0]
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["max_tokens"], 32)
        self.assertNotIn("tools", payload)
        self.assertIn("DESC", payload["messages"][0]["content"])
        self.assertIn("date", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1]["content"], self.example.text)

    def test_local_dotenv_and_environment_precedence(self):
        dotenv = Path(self.directory.name) / ".env"
        dotenv.write_text('# local settings\nDEEPSEEK_API_KEY="file-test" # account\n', encoding="utf-8-sig")
        observed = []

        def transport(payload, key, timeout):
            observed.append(key)
            return response()

        with patch("src.teacher.deepseek.DOTENV_FILE", dotenv), patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            teacher = DeepSeekTeacher(self.cache, limits=BudgetLimits(2, 1), transport=transport)
            teacher.query([self.example])
            os.environ["DEEPSEEK_API_KEY"] = "process-test"
            teacher = DeepSeekTeacher(self.cache, limits=BudgetLimits(2, 1), transport=transport)
            teacher.query([Example("item-2", "Where is Rome?")])
        self.assertEqual(observed, ["file-test", "process-test"])
        ledger = (self.cache / "ledger.jsonl").read_text(encoding="utf-8")
        for value in observed:
            self.assertNotIn(value, ledger)

    def test_invalid_paid_answer_and_retry_are_both_charged(self):
        teacher = self.teacher([response("Probably LOC"), response("LOC")])
        result = teacher.query([self.example])[0]
        self.assertEqual(len(self.calls), 2)
        self.assertEqual((result.input_tokens, result.output_tokens), (200, 4))
        summary = teacher.summary()
        self.assertEqual(summary["paid_request_attempts"], 2)
        self.assertAlmostEqual(result.cost, summary["model_cost_estimate_usd"])
        store = AnnotationStore(self.cache)
        self.assertEqual([x["outcome"] for x in store.events if x["kind"] == "finish"],
                         ["invalid_label", "ok"])
        annotation = next(iter(store.annotations.values()))
        self.assertEqual(annotation["cache_hit_tokens"], 40)
        self.assertEqual(annotation["cache_miss_tokens"], 160)

    def test_sequential_writer_respects_unpublished_parallel_spending(self):
        pending = self.cache / "parallel" / "manifest.json"
        pending.parent.mkdir(parents=True)
        pending.write_text('{"status":"partial"}', encoding="utf-8")
        with self.assertRaisesRegex(TeacherError, "Unpublished"):
            self.teacher().query([self.example])
        self.assertEqual(self.calls, [])

    def test_finish_length_is_invalid_even_if_text_is_a_label(self):
        teacher = self.teacher([response(finish="length"), response()])
        teacher.query([self.example])
        self.assertEqual(len(self.calls), 2)

    def test_exhausted_invalid_responses_remain_in_ledger(self):
        with self.assertRaises(TeacherError):
            self.teacher([response("other"), response("other")]).query([self.example])
        summary = AnnotationStore(self.cache).summary()
        self.assertEqual(summary["paid_request_attempts"], 2)
        self.assertEqual(summary["successful_annotations"], 0)
        self.assertGreater(summary["model_cost_estimate_usd"], 0)

    def test_cache_resume_uses_content_not_id(self):
        result = self.teacher().query([self.example])[0]
        teacher = self.teacher([])
        reused = teacher.query([Example("renamed", self.example.text)])[0]
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(reused.id, "renamed")
        self.assertEqual(result.cost, reused.cost)
        self.assertEqual(teacher.usage_records[0]["physical_cost_usd"], 0)

    def test_content_prompt_and_version_changes_do_not_hit_cache(self):
        self.teacher().query([self.example])
        self.teacher([response("NUM")]).query([Example("item-1", "How many days?")])
        self.teacher(config=TeacherConfig(annotation_version="new-campaign")).query([self.example])
        self.teacher(config=TeacherConfig(task_description="Use expected answer types.")).query([self.example])
        self.assertEqual(len(self.calls), 4)

    def test_timeout_is_persisted_and_never_auto_retried(self):
        with self.assertRaises(UnknownBillingError):
            self.teacher([TimeoutError("secret request content")]).query([self.example])
        with self.assertRaises(UnknownBillingError):
            self.teacher().query([self.example])
        self.assertEqual(len(self.calls), 1)
        raw = (self.cache / "ledger.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("secret request content", raw)
        self.assertNotIn("fake-never-sent", raw)

    def test_missing_usage_stops_without_retry_or_label_release(self):
        bad = response()
        del bad["usage"]
        with self.assertRaises(UnknownBillingError):
            self.teacher([bad]).query([self.example])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(AnnotationStore(self.cache).summary()["successful_annotations"], 0)

    def test_incomplete_request_blocks_resume(self):
        store = AnnotationStore(self.cache)
        store.append({"kind": "start", "attempt_id": "interrupted", "cache_key": "key", "reserved_usd": .001})
        with self.assertRaises(UnknownBillingError):
            self.teacher().query([self.example])
        self.assertFalse(self.calls)

    def test_call_budget_is_persistent_and_includes_invalid_attempts(self):
        teacher = self.teacher([response("bad"), response()], limits=BudgetLimits(1, 1.0))
        with self.assertRaises(BudgetExceeded):
            teacher.query([self.example])
        with self.assertRaises(BudgetExceeded):
            self.teacher(limits=BudgetLimits(1, 1.0)).query([self.example])
        self.assertEqual(len(self.calls), 1)

    def test_dollar_and_input_limits_stop_before_transport(self):
        with self.assertRaises(BudgetExceeded):
            self.teacher(limits=BudgetLimits(10, .000000001)).query([self.example])
        with self.assertRaises(BudgetExceeded):
            self.teacher(limits=BudgetLimits(10, 1.0, max_input_bytes=10)).query([self.example])
        self.assertFalse(self.calls)

    def test_unexpected_usage_records_cost_and_blocks_further_calls(self):
        with self.assertRaises(BudgetExceeded):
            self.teacher([response(miss=100000)]).query([self.example])
        with self.assertRaises(BudgetExceeded):
            self.teacher().query([self.example])
        self.assertEqual(len(self.calls), 1)
        self.assertGreater(AnnotationStore(self.cache).summary()["model_cost_estimate_usd"], 0)

    def test_replay_gate_is_fresh_per_instance_and_preserves_deployment_cost(self):
        original = self.teacher([response(), response("NUM")]).query(
            [self.example, Example("item-2", "How many days?")])
        first, second = ReplayTeacher(self.cache), ReplayTeacher(self.cache)
        self.assertEqual(first.released_ids, frozenset())
        observed = first.query([self.example])[0]
        self.assertEqual(first.released_ids, frozenset({"item-1"}))
        self.assertEqual(second.released_ids, frozenset())
        self.assertEqual(observed.cost, original[0].cost)
        self.assertEqual(first.usage_records[0]["physical_cost_usd"], 0)
        self.assertEqual(len(self.calls), 2)

    def test_replay_missing_batch_is_atomic_and_changed_released_id_fails(self):
        self.teacher().query([self.example])
        replay = ReplayTeacher(self.cache)
        with self.assertRaises(TeacherError):
            replay.query([self.example, Example("missing", "Not cached")])
        self.assertFalse(replay.released_ids)
        replay.query([self.example])
        with self.assertRaises(TeacherError):
            replay.query([Example(self.example.id, "changed text")])

    def test_damaged_ledger_is_rejected(self):
        self.cache.mkdir()
        (self.cache / "ledger.jsonl").write_text('{"schema":', encoding="utf-8")
        with self.assertRaises(TeacherError):
            AnnotationStore(self.cache)

    def test_tier_schedule_boundaries_and_weekend(self):
        def tier(day, hour):
            return _tier(datetime(2026, 11, day, hour, tzinfo=timezone.utc).timestamp())[1]
        self.assertEqual(tier(30, 1), 1.0)
        self.assertEqual(tier(30, 4), .5)
        self.assertEqual(tier(30, 6), 1.0)
        self.assertEqual(tier(30, 10), .5)
        self.assertEqual(tier(29, 2), .5)

    def test_cli_rejects_labeled_input(self):
        path = Path(self.directory.name) / "input.jsonl"
        path.write_text(json.dumps({"id": "1", "text": "x", "label": "LOC"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            read_examples(path)

    def test_cli_plan_and_replay_are_network_free(self):
        self.teacher().query([self.example])
        path = Path(self.directory.name) / "input.jsonl"
        path.write_text(json.dumps({"id": self.example.id, "text": self.example.text}), encoding="utf-8")
        output = Path(self.directory.name) / "answers.jsonl"
        common = ["--input", str(path), "--cache", str(self.cache)]
        with patch("src.teacher.deepseek._http_transport", side_effect=AssertionError("network forbidden")):
            with redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(main(["plan", *common]), 0)
                self.assertIn('"new_unique_annotations": 0', captured.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["replay", *common, "--output", str(output)]), 0)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["teacher_label"], "LOC")

    def test_cli_paid_flag_required_before_any_transport(self):
        path = Path(self.directory.name) / "input.jsonl"
        path.write_text(json.dumps({"id": "1", "text": "Where?"}), encoding="utf-8")
        with patch("src.teacher.deepseek._http_transport", side_effect=AssertionError("network forbidden")):
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["annotate", "--input", str(path), "--cache", str(self.cache),
                                       "--max-calls", "1", "--max-dollars", ".1"]), 2)

    def test_custom_labels_get_generic_prompt_and_unknown_model_is_rejected(self):
        custom = TeacherConfig(labels=("negative", "positive"))
        self.assertNotIn("TREC", custom.task_description)
        self.assertNotIn("ABBR", custom.request("hello")["messages"][0]["content"])
        with self.assertRaises(ValueError):
            TeacherConfig(model="unpriced-model")

    def test_alias_and_explicit_response_names_do_not_falsely_trigger_drift(self):
        named = response("NUM")
        named["model"] = "DeepSeek-V4.1-Flash-1017"
        named["system_fingerprint"] = "another-backend"
        self.teacher([response(), named]).query([self.example, Example("2", "How many days?")])
        manifest = ReplayTeacher(self.cache).campaign_manifest
        self.assertFalse(manifest["has_conflicting_explicit_revisions"])
        self.assertFalse(manifest["all_responses_explicitly_versioned"])
        self.assertEqual(manifest["explicit_model_revisions"], ["deepseek-v4.1-flash-1017"])
        self.assertEqual(len(manifest["system_fingerprints"]), 2)

    def test_conflicting_explicit_revisions_are_recorded_and_block_replay(self):
        first, second = response(), response("NUM")
        first["model"] = "DeepSeek-V4-Flash-0731"
        second["model"] = "DeepSeek-V4.1-Flash-1017"
        with self.assertRaises(TeacherError):
            self.teacher([first, second]).query([self.example, Example("2", "How many days?")])
        summary = AnnotationStore(self.cache).summary()
        self.assertEqual(summary["paid_request_attempts"], 2)
        self.assertGreater(summary["model_cost_estimate_usd"], 0)
        self.assertTrue(summary["campaign"]["has_conflicting_explicit_revisions"])
        with self.assertRaises(TeacherError):
            ReplayTeacher(self.cache)
        with self.assertRaises(TeacherError):
            self.teacher().query([self.example])
        self.assertEqual(len(self.calls), 2)

    def test_intentional_new_campaign_does_not_conflict_with_old_model(self):
        first, second = response(), response()
        first["model"] = "DeepSeek-V4-Flash-0731"
        second["model"] = "DeepSeek-V4.1-Flash-1017"
        self.teacher([first]).query([self.example])
        new_config = TeacherConfig(annotation_version="separate-campaign")
        self.teacher([second], config=new_config).query([self.example])
        manifest = ReplayTeacher(self.cache, new_config).campaign_manifest
        self.assertFalse(manifest["has_conflicting_explicit_revisions"])
        self.assertTrue(manifest["all_responses_explicitly_versioned"])
        self.assertFalse(AnnotationStore(self.cache).summary()["campaign"]["has_conflicting_explicit_revisions"])


if __name__ == "__main__":
    unittest.main()
