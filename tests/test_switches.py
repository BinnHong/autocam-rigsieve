"""Distinguish a reproduced switch from selecting a third path."""
import unittest

from restoration.stats import switch_counts


def example(token, candidate_change, score_change, delta):
    frame = {"sample_token": token, "split": "dev", "method": "Token-L2 Compiler",
             "delta_fde_m": delta, "switch_full": True, "full_choice": 0, "fixed_choice": 1}
    cells = {(0, 0): 0, (1, 0): candidate_change, (0, 1): score_change, (1, 1): 1}
    trials = [{"sample_token": token, "split": "dev", "candidate_domain": i, "scorer_domain": j,
               "choice": choice} for (i, j), choice in cells.items()]
    return frame, trials


class SwitchTest(unittest.TestCase):
    def test_count_only_the_reduced_winner(self):
        panel = [example("a", 1, 0, .5), example("b", 0, 1, 2),
                 example("c", 1, 1, -1.4), example("d", 2, 0, -.2)]
        primary = [frame for frame, _ in panel]
        primary.append(dict(primary[0], sample_token="stable", fixed_choice=0,
                            switch_full=False, delta_fde_m=-.05))
        crossed = [row for _, cells in panel for row in cells]
        result = switch_counts(primary, list(reversed(crossed)))[0]
        self.assertEqual(result["frames"], 5)
        for key in ("candidates_only", "scorer_only", "either_alone", "neither_alone"):
            self.assertEqual(result[key], 1)
        self.assertEqual(result["improved_on_switch"], 2)
        self.assertEqual(result["severe_on_switch"], 1)
        self.assertEqual(result["max_abs_delta_fde_no_switch_m"], .05)

    def test_reject_missing_or_unmatched_cells(self):
        frame, cells = example("a", 1, 0, 1)
        for invalid in ([], cells[:-1], cells + cells[:1],
                        [*cells[:-1], dict(cells[-1], choice=0)],
                        [*cells[:-1], dict(cells[-1], sample_token="b")]):
            with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                switch_counts([frame], invalid)


if __name__ == "__main__":
    unittest.main()
