"""Small, anonymous fixtures for the fixed-view publication summaries."""
import json
import unittest

from scripts.summarize_views import (
    FIXED, FULL, METHODS, VIEWS, matched_lists, read_selection, sensitivity, summarize_selection, timing,
)


def panel():
    for frame, scene in (("first-frame", "scene-a"), ("second-frame", "scene-b")):
        for method in METHODS:
            for seed in (range(5) if method == "Random" else ("",)):
                yield {"sample_token": frame, "scene": scene, "rig_id": "profile-a",
                       "method": method, "views_used": VIEWS.get(method, 36), "seed": str(seed),
                       "ade_m": 1, "fde_m": seed if seed != "" else 2, "relative_l2": .02,
                       "view_indices": json.dumps(list(range(VIEWS.get(method, 36))))}


class SelectionTest(unittest.TestCase):
    def test_complete_random_panel(self):
        out = summarize_selection(*read_selection(list(panel())[::-1]))
        self.assertEqual(out["delta_fde"]["frames"], 2)
        self.assertEqual(out["methods"]["Random"]["mean_fde_m"], 2)
        self.assertEqual(out["delta_fde"]["severe_increases"], 0)
        self.assertEqual(out["methods"][FIXED]["mean_relative_l2"], .02)

    def test_list_comparison_uses_membership(self):
        records = list(panel())
        first = next(row for row in records if row["method"] == "Winner-count")
        first["view_indices"] = json.dumps(list(reversed(range(36))))
        self.assertEqual(matched_lists(records), 2)
        first["view_indices"] = json.dumps(list(range(1, 37)))
        self.assertEqual(matched_lists(records), 1)
        first["view_indices"] = "[1, 1]"
        with self.assertRaises(ValueError):
            matched_lists(records)

    def test_missing_seed_duplicate_or_invalid_score(self):
        records = list(panel())
        for case in ([r for r in records if r["seed"] != "3"], records + records[:1],
                     [dict(records[0], fde_m="NaN"), *records[1:]],
                     [dict(records[0], scene="other"), *records[1:]]):
            with self.assertRaises(ValueError):
                read_selection(case)

    def test_leave_one_out_uses_whole_scenes_and_strict_threshold(self):
        out = sensitivity({"a": -5, "b": 1, "c": 2, "d": 0},
                          {"a": 1, "b": 1, "c": 2, "d": 3})
        self.assertEqual(out["severe_increases"], 1)
        self.assertEqual(out["median_m"], .5)
        self.assertEqual(out["without_largest_gain_m"], 1)
        self.assertAlmostEqual(out["without_largest_loss_m"], -4/3)
        self.assertEqual(out["leave_one_scene_out_min_m"], -4/3)
        self.assertEqual(out["leave_one_scene_out_max_m"], 1)


class TimingTest(unittest.TestCase):
    def setUp(self):
        self.ids, self.means = read_selection(panel())
        self.env = {"measured_sample_tokens": list(self.ids), "repeats": 3,
                    "warmup_sample_tokens": ["first-frame"], "warmup_per_mode": 1,
                    "hostname": "private-computer"}
        self.records = []
        for key, (scene, rig) in self.ids.items():
            for i in range(0 if key == "first-frame" else 1, 4):
                for mode, views in VIEWS.items():
                    durations = (2000, 1000) if key == "first-frame" else (8000, 8000)
                    self.records.append({
                        "sample_token": key, "scene": scene, "rig_id": rig,
                        "repeat": i, "mode": mode, "warmup": str(i == 0),
                        "views_encoded": views, "views_rendered": views,
                        "total_ms": durations[mode == FIXED] if i else 99999,
                        "ade_m": 1, "fde_m": 2, "pooled_error_max": 0, "path_error_max": 0,
                    })

    def report(self, records):
        return timing(records, self.env, self.ids, self.means)

    def test_ratio_of_medians_and_median_of_paired_reductions(self):
        result = self.report(self.records[::-1])
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["calls_per_mode"], 6)
        self.assertEqual(result["frames_faster"], 1)
        self.assertEqual(result["methods"][FULL]["median_s"], 5)
        self.assertAlmostEqual(result["reduction_pct"], 10)
        self.assertEqual(result["median_frame_reduction_pct"], 25)
        self.assertEqual(result["median_saved_s"], .5)
        for private in ("first-frame", "scene-a", "profile-a", "private-computer"):
            self.assertNotIn(private, json.dumps(result))

    def test_reject_incomplete_pairs_and_wrong_inputs(self):
        with self.assertRaises(ValueError):
            self.report(self.records[:-1])
        with self.assertRaises(ValueError):
            self.report(self.records + self.records[:1])
        for change in ({"warmup": "True"}, {"views_encoded": 47}, {"scene": "wrong"},
                       {"fde_m": 5}, {"total_ms": 0}, {"total_ms": "nan"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.report([*self.records[:-1], dict(self.records[-1], **change)])


if __name__ == "__main__":
    unittest.main()
