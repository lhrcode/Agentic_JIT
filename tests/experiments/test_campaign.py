import unittest

from src.evaluation.campaign import _break_even, _component_costs


class CampaignTests(unittest.TestCase):
    def test_cost_curve_requires_all_four_model_operations_per_batch(self):
        usage = [{"operation": name, "deployment_cost": cost} for name, cost in
                 (("embedding", .1), ("student_train", .2),
                  ("embedding", .3), ("student_predict", .4),
                  ("embedding", .5), ("student_train", .6))]
        warmup, batch = _component_costs(usage, 1)
        self.assertAlmostEqual(warmup, .3)
        self.assertAlmostEqual(batch, 1.8)
        usage[2]["operation"] = "student_train"
        with self.assertRaises(ValueError):
            _component_costs(usage, 1)

    def test_break_even_reports_only_sustained_batch_crossing(self):
        curve = [{"requests": n, "deployment_cost_usd": own,
                  "always_teacher_cost_usd": baseline,
                  "student_compute_cumulative_usd": .1}
                 for n, own, baseline in ((200, 1.1, 1.0), (400, 1.9, 2.0),
                                          (600, 3.1, 3.0), (800, 3.8, 4.0))]
        value = _break_even(curve)
        self.assertEqual(value["first_cheaper_batch_boundary"], 400)
        self.assertEqual(value["sustained_cheaper_batch_boundary_in_observed_horizon"], 800)


if __name__ == "__main__":
    unittest.main()
