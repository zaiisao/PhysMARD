import unittest
import torch
from cfg_schedule import (GuidanceBudgetRecorder, budget_matched_constant_scale,
                         guidance_scale, nominal_budget, normalized_progress,
                         schedule_fraction)


class ScheduleTests(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(normalized_progress(0, 18, 0, 50), (0.0, 0.0))
        self.assertEqual(normalized_progress(17, 18, 49, 50), (1.0, 1.0))
        self.assertEqual(guidance_scale("constant", 0, 18, 0, 50), 4.5)
        self.assertEqual(guidance_scale("joint_increasing", 0, 18, 0, 50), 1.0)
        self.assertEqual(guidance_scale("joint_increasing", 17, 18, 49, 50), 4.5)

    def test_interval_and_target_edges(self):
        self.assertEqual(schedule_fraction("ddpm_limited", 0, .25), 1)
        self.assertEqual(schedule_fraction("ddpm_limited", 0, .75), 1)
        self.assertEqual(schedule_fraction("ddpm_limited", 0, .249999), 0)
        self.assertEqual(schedule_fraction("early_suppression", .399, .399), 0)
        self.assertEqual(schedule_fraction("early_suppression", .4, 0), 1)

    def test_budget_fixtures(self):
        self.assertAlmostEqual(nominal_budget("constant"), 3.5)
        self.assertAlmostEqual(nominal_budget("ddpm_increasing", 2, 3), 1.75)
        self.assertAlmostEqual(nominal_budget("mar_increasing", 2, 3), 1.75)
        self.assertAlmostEqual(budget_matched_constant_scale("ddpm_increasing", 2, 3), 2.75)

    def test_realized_budget_fixture(self):
        recorder = GuidanceBudgetRecorder()
        recorder(mar_index=0, reverse_index=0, scale=4.5,
                 direction=torch.tensor([[3.0, 4.0], [0.0, 2.0]]))
        result = recorder.summary()
        self.assertAlmostEqual(result["realized_additional_cfg_displacement_sum"], 24.5)
        self.assertEqual(result["stages"][0]["selected_tokens"], 2)

    def test_index_validation(self):
        with self.assertRaises(IndexError):
            normalized_progress(18, 18, 0, 50)


if __name__ == "__main__":
    unittest.main()
