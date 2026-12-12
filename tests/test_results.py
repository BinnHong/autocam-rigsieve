"""Consistency checks for the shared tables. Only the Python standard library is needed."""
import csv
import json
from pathlib import Path
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "results"


def table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class AggregateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policies = {(r["split"], r["policy"]): r for r in table("policies.csv")}
        cls.controls = json.loads((RESULTS / "decision.json").read_text(encoding="utf-8"))["splits"]

    def test_plot_inputs_agree_with_policy_table(self):
        rows = table("metrics.csv")
        values = {r["id"]: float(r["value"]) for r in rows}
        self.assertEqual(len(values), len(rows))
        reduction = 100 * (1 - values["latency_static"] / values["latency_full"])
        self.assertAlmostEqual(reduction, values["latency_reduction"], delta=.05)
        for label, size in (("full", 47), ("static", 36)):
            row = self.policies["holdout", f"fixed{size}"]
            for metric in ("ade", "fde"):
                self.assertAlmostEqual(values[f"{metric}_holdout_{label}"],
                                       float(row[f"mean_{metric}"]), delta=.0005)
        for name in ("endpoint", "probe"):
            row = self.policies["dev", name]
            self.assertEqual(values["views_" + name], float(row["mean_views"]))
            self.assertEqual(values["severe_" + name], int(row["severe_count"]))

    def test_reference_costs_and_matched_controls(self):
        for split, controls in self.controls.items():
            probe = self.policies[split, "probe"]
            fallback = controls["fallbacks"] / int(probe["n"])
            self.assertAlmostEqual(float(probe["mean_views"]), 30 + 17 * fallback)
            self.assertAlmostEqual(float(probe["mean_calls"]), 2 + fallback)
            self.assertEqual(controls["severe_missed"], int(probe["severe_count"]))
            self.assertEqual(controls["severe_caught"] + controls["severe_missed"],
                             int(self.policies[split, "fixed30"]["severe_count"]))
            for name in ("adjacent", "random_30_47"):
                mix = controls[name]
                p = mix["prob_high"]
                low = self.policies[split, f"fixed{mix['low']}"]
                high = self.policies[split, f"fixed{mix['high']}"]
                self.assertAlmostEqual(float(probe["mean_views"]), (1-p)*mix["low"] + p*mix["high"])
                expected = (1-p)*float(low["mean_fde"]) + p*float(high["mean_fde"])
                self.assertAlmostEqual(mix["mean_fde"], expected)

    def test_rankings_keep_undefined_metrics(self):
        for row in table("rankings.csv"):
            size = int(row["n"])
            events = int(row["positives"])
            self.assertEqual(size, int(self.policies[row["split"], "fixed47"]["n"]))
            self.assertTrue(0 <= int(row["positive_scenes"]) <= events <= size)
            for metric in ("auroc", "average_precision"):
                if events in (0, size):
                    self.assertEqual(row[metric], "NA")
                else:
                    self.assertTrue(0 <= float(row[metric]) <= 1)

    def test_winner_changes_partition_the_cases(self):
        metrics = {r["id"]: r for r in table("metrics.csv")}
        single = metrics["restore_dev_half"]
        self.assertEqual(int(single["n"]), int(self.policies["dev", "fixed36"]["severe_count"]))
        self.assertLessEqual(int(single["value"]), int(single["n"]))
        interventions = 47 + sum(int(metrics[k]["n"]) for k in ("restore_one", "restore_pair", "swap_best"))
        self.assertEqual(int(metrics["restore_batch_match"]["n"]), interventions)
        self.assertEqual(int(metrics["restore_batch_match"]["value"]), interventions)
        rows = table("switches.csv")
        self.assertCountEqual([r["split"] for r in rows], ["dev", "holdout"])
        for row in rows:
            policy = self.policies[row["split"], "fixed36"]
            self.assertEqual(int(row["frames"]), int(policy["n"]))
            changed = int(row["switches"])
            counts = ("candidates_only", "scorer_only", "either_alone", "neither_alone")
            self.assertEqual(changed, sum(int(row[k]) for k in counts))
            self.assertLessEqual(int(row["improved_on_switch"]) + int(row["worse_on_switch"]), changed)
            if float(row["max_abs_delta_fde_no_switch_m"]) <= 1:
                self.assertEqual(int(row["severe_on_switch"]), int(policy["severe_count"]))

    def test_fixed_list_errors_and_sensitivity(self):
        report = json.loads((RESULTS / "view_selection.json").read_text(encoding="utf-8"))
        methods = report["methods"]
        full, fixed = methods["Full"], methods["Token-L2 Compiler"]
        delta = report["delta_fde"]
        n, avg = delta["frames"], delta["mean_m"]
        self.assertEqual(n, int(self.policies["holdout", "fixed36"]["n"]))
        self.assertEqual(n, delta["improved"] + delta["worse"])
        self.assertAlmostEqual(avg, fixed["mean_fde_m"] - full["mean_fde_m"])
        self.assertAlmostEqual((n * avg - delta["min_m"]) / (n-1), delta["without_largest_gain_m"])
        self.assertAlmostEqual((n * avg - delta["max_m"]) / (n-1), delta["without_largest_loss_m"])
        self.assertEqual(report["winner_coverage_identical_frames"], n)
        self.assertEqual(methods["Winner-count"], methods["Coverage Compiler"])
        for mode in (full, fixed):
            policy = self.policies["holdout", "fixed" + str(mode["views"])]
            for field in ("mean_ade", "mean_fde"):
                self.assertAlmostEqual(mode[field+"_m"], float(policy[field]), delta=1e-4)

    def test_each_timing_run_matches_its_own_frame_set(self):
        report = json.loads((RESULTS / "view_selection.json").read_text(encoding="utf-8"))
        metric = {row["id"]: float(row["value"]) for row in table("metrics.csv")}
        for run, n in (("original", 10), ("paired", 40)):
            time = report["timing"][run]
            self.assertEqual(time["frames"], n)
            self.assertEqual(time["calls_per_mode"], n * time["repeats"])
            self.assertEqual(len(time["per_repeat_reduction_pct"]), time["repeats"])
            self.assertTrue(0 <= time["frames_faster"] <= n)
            full = time["methods"]["Full"]
            fixed = time["methods"]["Token-L2 Compiler"]
            self.assertAlmostEqual(time["reduction_pct"], 100 * (1 - fixed["median_s"] / full["median_s"]))
            self.assertAlmostEqual(time["mean_delta_fde_m"], fixed["mean_fde_m"] - full["mean_fde_m"])
            sample = "timed" if run == "original" else "holdout"
            for name, arm in (("full", full), ("static", fixed)):
                self.assertAlmostEqual(arm["mean_fde_m"], metric[f"fde_{sample}_{name}"], delta=.0005)
                if run == "original":
                    self.assertAlmostEqual(arm["median_s"], metric["latency_" + name], delta=.0005)
            self.assertAlmostEqual(time["mean_delta_fde_m"], metric["delta_" + sample], delta=.0005)


if __name__ == "__main__":
    unittest.main()
