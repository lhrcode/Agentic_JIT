"""Checks for the exploratory model selector and economics calculations."""

import unittest

from examples.analyze_economics import hardware_daily_usd, observed_error_tradeoff, scenario_net
from examples.run_student_ladder import choose


class ExtensionTests(unittest.TestCase):
    def test_selection_uses_independent_teacher_feedback_only(self):
        candidates = [
            {"name": "test_winner", "teacher_validation": {"accuracy": .6, "macro_f1": .6},
             "calibration": {"accuracy": 1.0}, "test": {"accuracy": 1.0},
             "trainable_parameters": 1},
            {"name": "teacher_winner", "teacher_validation": {"accuracy": .7, "macro_f1": .65},
             "calibration": {"accuracy": .0}, "test": {"accuracy": .0},
             "trainable_parameters": 100},
        ]
        self.assertEqual(choose(candidates)["name"], "teacher_winner")

    def test_depreciation_is_reserved_share_over_life(self):
        scenario = {"purchase_usd": 1200, "residual_usd": 200,
                    "useful_life_years": 3, "service_share": .1,
                    "incremental_active_watts": 25, "electricity_usd_per_kwh": .25}
        self.assertAlmostEqual(hardware_daily_usd(scenario), 100 / (365 * 3))
        method = {"reference_warmup_teacher_usd": 0, "reference_stream_teacher_usd_per_request": .01,
                  "warmup_teacher_usd": 0, "stream_teacher_usd_per_request": .005,
                  "warmup_student_cpu_seconds": 0, "stream_student_cpu_seconds_per_request": 1,
                  "reference_accuracy": .9, "returned_accuracy": .8}
        result = scenario_net(method, 100, 1, scenario, error_loss=.02)
        expected = 1 - .5 - hardware_daily_usd(scenario) - 100 * 25 / 3_600_000 * .25 - .2
        self.assertAlmostEqual(result["net_benefit_usd"], expected)

    def test_error_loss_break_even_uses_excess_errors(self):
        method = {"reference_accuracy": .9, "returned_accuracy": .8,
                  "observed_reference_usd": 5, "observed_deployment_usd": 3}
        tradeoff = observed_error_tradeoff(method, .005)
        self.assertAlmostEqual(tradeoff["additional_errors_per_4000"], 400)
        self.assertAlmostEqual(tradeoff["zero_net_error_loss_usd"], .005)
        self.assertAlmostEqual(tradeoff["net_benefit_after_errors_usd"], 0)


if __name__ == "__main__":
    unittest.main()
