# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import unittest

from alpha_nist_tools.report.refresh_results import append_section, render_section, summarize, training_rows


def fixture():
    rows = [
        {
            "_step": step,
            "_timestamp": 1000 + step * 12,
            "Train/mean_reward": float(step),
            "Perf/total_fps": 29000,
            "Fixation/goal_fraction": 0.2,
            "Loss/value": 0.1,
            "Loss/surrogate": 0.01,
            "Loss/entropy": 1.7,
        }
        for step in [0, 1]
    ]
    return {
        "history": rows,
        "history_max_step_exclusive": 2,
        "selection": {"key": "ppo", "label": "PPO", "gpus": 8, "envs_per_gpu": 1280, "rollout_steps": 32},
        "captured_at_utc": "1970-01-01T00:17:00+00:00",
        "state": "running",
        "workflow": {"status": "RUNNING"},
        "url": "https://example.com/run",
        "images": {},
    }


class RefreshTests(unittest.TestCase):
    def test_experience_includes_zero_based_first_update(self):
        record = fixture()
        result = summarize(record)
        self.assertEqual(result["completed_updates"], 2)
        self.assertEqual(result["environment_steps"], 655360)
        self.assertEqual(result["last_history_age_seconds"], 8)
        self.assertEqual(result["nonfinite_losses"], [])

    def test_duplicate_or_out_of_bound_history_rejected(self):
        record = fixture()
        record["history"].append(record["history"][0])
        with self.assertRaises(ValueError):
            training_rows(record)
        record = fixture()
        record["history_max_step_exclusive"] = 1
        with self.assertRaises(ValueError):
            training_rows(record)

    def test_nonfinite_losses_are_reported_even_if_latest_is_finite(self):
        record = fixture()
        record["history"][0]["Loss/value"] = float("nan")
        result = summarize(record)
        self.assertEqual(result["nonfinite_losses"], [{"iteration": 0, "key": "Loss/value"}])
        self.assertEqual(result["latest_losses"]["Loss/value"], 0.1)

    def test_sparse_fixation_logging_is_not_filled_with_zero(self):
        record = fixture()
        del record["history"][0]["Fixation/goal_fraction"]
        self.assertEqual(summarize(record)["recent_goal_fraction_median"], 0.2)
        del record["history"][1]["Fixation/goal_fraction"]
        self.assertIsNone(summarize(record)["recent_goal_fraction_median"])

    def test_learned_gaze_uses_current_observation_grasp_occupancy(self):
        record = fixture()
        record["selection"]["gaze_mode"] = "learned_oracle"
        for row in record["history"]:
            row.update({"Gaze/goal_target_fraction": 0.4, "Loss/oracle": 0.1, "Loss/oracle_valid": 1.0})
        self.assertEqual(summarize(record)["recent_goal_fraction_median"], 0.4)
        self.assertEqual(summarize(record)["grasp_metric"], "Gaze/goal_target_fraction")

    def test_learned_gaze_continuation_reports_lineage_and_missing_heatmaps(self):
        record = fixture()
        record["selection"].update(
            gaze_mode="learned_oracle", resume_iteration=601, parent_workflow="original-ppo", budget_iterations=15000
        )
        for row in record["history"]:
            row["_step"] += 601
            row["Loss/oracle"] = 0.2
            row["Loss/oracle_valid"] = 1.0
        record["history_max_step_exclusive"] = 603
        result = summarize(record)
        self.assertEqual(result["environment_steps"], 603 * 8 * 1280 * 32)
        self.assertEqual(result["first_history_iteration"], 601)
        section = render_section(
            {"captured_at_utc": record["captured_at_utc"], "runs": [record]}, [result], "capture-", "capture-1"
        )
        self.assertIn("checkpoint 600", section)
        self.assertIn("not yet logged", section)
        self.assertIn("gaze-curves.png", section)
        self.assertIn("not gaze accuracy", section)
        record["history"][0]["Loss/oracle"] = float("nan")
        self.assertEqual(summarize(record)["nonfinite_losses"], [{"iteration": 601, "key": "Loss/oracle"}])

    def test_append_preserves_earlier_prose_and_videos_and_rejects_duplicate(self):
        original = (
            '<html><body><video src="first.mp4"></video><p>Historical result</p>'
            "<footer>Original date</footer></body></html>"
        )
        section = '<section id="capture-1">Fresh results</section>'
        appended = append_section(original, section, "capture-1")
        self.assertEqual(appended.replace(section + "\n", "", 1), original)
        with self.assertRaises(ValueError):
            append_section(appended, section, "capture-1")


if __name__ == "__main__":
    unittest.main()


def test_saved_environment_fields_ignore_unrelated_numpy_objects(tmp_path):
    from alpha_nist_tools.report.saved_config import load_saved_field

    path = tmp_path / "env.yaml"
    path.write_text(
        "scene:\n  num_envs: 16\n  offset: !!python/tuple [1, 2, 3]\n"
        "  asset: !!python/object/apply:numpy._core.multiarray.scalar []\n"
    )
    assert load_saved_field(path, "scene", "num_envs") == 16
    assert load_saved_field(path, "scene", "offset") == (1, 2, 3)
