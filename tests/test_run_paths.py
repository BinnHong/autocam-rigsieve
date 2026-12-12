"""Check fresh output paths and reuse of existing experiment files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_paths import (new_output, prefix_input, reference_inputs, study_dir,
                       verify_reference_inputs)


class RunPathsTest(unittest.TestCase):
    def test_explicit_output_is_never_reused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "runs" / "example"
            self.assertEqual(new_output(output, root, "sample-"), output)
            with self.assertRaises(FileExistsError):
                new_output(output, root, "sample-")
            self.assertNotEqual(new_output(None, root, "sample-"), new_output(None, root, "sample-"))

    def test_prefer_current_layout_when_both_caches_exist(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            archived = runs / "mini-poc"
            current = runs / "view_selection"
            self.assertEqual(study_dir("view_selection", runs), current)
            archived.mkdir()
            self.assertEqual(study_dir("view_selection", runs), archived)
            current.mkdir()
            self.assertEqual(study_dir("view_selection", runs), current)

    def test_read_older_prefixes_without_filling_gaps_in_new_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "t17_prefix_records.csv").touch()
            (root / "t17_candidates.npz").touch()
            self.assertEqual(prefix_input(root, "candidates.npz"), root / "t17_candidates.npz")
            self.assertEqual(prefix_input(root, "policy_exit_frames.csv"), root / "t20_policy_exit_frames.csv")
            self.assertEqual(prefix_input(root, "provenance.json"), root / "provenance.json")
            (root / "prefix_records.csv").touch()
            self.assertEqual(prefix_input(root, "candidates.npz"), root / "candidates.npz")
            self.assertFalse(prefix_input(root, "candidates.npz").exists())

    def test_reject_protocol_drift_and_changed_prefix_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root / "protocol.md"
            plan.write_text("frozen")
            for name in ("provenance.json", "candidates.npz", "prefix_records.csv"):
                (root / name).write_text(name)
            source = reference_inputs(root, plan)
            verify_reference_inputs(root, plan, source)
            plan.write_text("edited")
            with self.assertRaisesRegex(ValueError, "protocol"):
                verify_reference_inputs(root, plan, source)
            plan.write_text("frozen")
            (root / "prefix_records.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "prefix files"):
                verify_reference_inputs(root, plan, source)


if __name__ == "__main__":
    unittest.main()
