import copy
import unittest

from src.baselines.price_local import price_runs


def event(i):
    return {"id": str(i), "phase": "warmup" if i == 1 else "stream",
            "request_number": i, "cumulative_deployment_cost": 0.0}


def usage(operation, number, **fields):
    return {"operation": operation, "after_request": number,
            "phase": "warmup" if number == 1 else "stream", "chargeable": True, **fields}


def inputs():
    always = {"method": "always_teacher", "events": [event(i) for i in range(1, 5)],
              "usage": [usage("teacher", i, recorded_teacher_latency_ms=10) for i in range(1, 5)], "metadata": {}}
    fixed = {"method": "fixed_student", "events": [event(i) for i in range(1, 5)], "metadata": {"encoder_device": "cpu"},
             "usage": [usage("teacher", 1, recorded_teacher_latency_ms=10),
                       usage("embedding", 1, deployment_compute_ms=4, deployment_setup_ms=5, deployment_overhead_ms=1),
                       usage("student_train", 1, deployment_compute_ms=20),
                       *[usage("student_predict", i, deployment_compute_ms=2) for i in range(2, 5)],
                       usage("student_predict_inclusive_wall", 2, wall_ms=999999, chargeable=False)]}
    decider = {"method": "decider", "events": [event(i) for i in range(1, 5)],
               "metadata": {"decider": {"device": "cuda"}},
               "usage": [usage("decider_load", 1, wall_ms=50),
                         *[usage("decider_predict", i, wall_ms=20) for i in range(1, 5)]]}
    base = {"input_files": {"teacher_records": {"sha256": "bank-sha"}}, "runs": [always, fixed],
            "summaries": [{"method": "always_teacher", "returned_accuracy": 0.75},
                          {"method": "fixed_student", "returned_accuracy": 0.5}]}
    other = {"runs": [decider], "summaries": [{"method": "decider", "returned_accuracy": 1.0}]}
    manifest = {"model": "Qwen/test", "revision": "frozen", "load_ms": 100, "output_sha256": "bank-sha",
                "api_usd": 0, "device": "cuda"}
    return [base, other], manifest


class LocalPricingTests(unittest.TestCase):
    def test_exact_component_prices_once_and_preserves_original(self):
        payloads, manifest = inputs()
        original = copy.deepcopy(payloads)
        result = price_runs(payloads, manifest, cpu_per_hour=360, gpu_per_hour=3600)
        summaries = {row["method"]: row for row in result["summaries"]}
        self.assertAlmostEqual(summaries["always_teacher"]["deployment_cost"], 0.14)
        self.assertAlmostEqual(summaries["fixed_student"]["deployment_cost"], 0.1136)
        self.assertAlmostEqual(summaries["decider"]["deployment_cost"], 0.13)
        self.assertEqual(summaries["fixed_student"]["priced_resource_ms"], {"cpu": 36, "gpu": 110})
        self.assertEqual(summaries["fixed_student"]["break_even"]["first_cheaper_request"], 2)
        self.assertEqual(summaries["fixed_student"]["returned_accuracy"], 0.5)
        self.assertEqual(payloads, original)
        for run in result["runs"]:
            self.assertAlmostEqual(run["events"][-1]["cumulative_deployment_cost"], summaries[run["method"]]["deployment_cost"])

    def test_missing_load_time_requires_explicit_override(self):
        payloads, manifest = inputs()
        del manifest["load_ms"]
        with self.assertRaises(ValueError):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)
        result = price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1, qwen_load_ms=100)
        self.assertTrue(result["scenario"]["qwen_load_override"])

    def test_incompatible_horizons_and_teacher_hash_rejected(self):
        payloads, manifest = inputs()
        payloads[1]["runs"][0]["events"][0]["id"] = "other"
        with self.assertRaises(ValueError):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)
        payloads, manifest = inputs()
        payloads[0]["input_files"]["stream"] = {"sha256": "original-texts"}
        payloads[1]["input_files"] = {"stream": {"sha256": "other-texts-same-ids"}}
        with self.assertRaisesRegex(ValueError, "inconsistent stream"):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)
        payloads, manifest = inputs()
        manifest["output_sha256"] = "different"
        with self.assertRaises(ValueError):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)

    def test_old_cache_accounting_and_unknown_components_rejected(self):
        payloads, manifest = inputs()
        del payloads[0]["runs"][1]["usage"][1]["deployment_setup_ms"]
        with self.assertRaises(ValueError):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)
        payloads, manifest = inputs()
        payloads[0]["runs"][1]["usage"][1]["operation"] = "unpriced_component"
        with self.assertRaises(ValueError):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)

    def test_invalid_prices_or_device_are_not_silently_accepted(self):
        payloads, manifest = inputs()
        for rate in [-1, float("nan"), True]:
            with self.assertRaises(ValueError):
                price_runs(payloads, manifest, cpu_per_hour=rate, gpu_per_hour=1)
        manifest["device"] = "cpu"
        with self.assertRaises(ValueError):
            price_runs(payloads, manifest, cpu_per_hour=0.1, gpu_per_hour=1)


if __name__ == "__main__":
    unittest.main()
