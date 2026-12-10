import unittest

from build_real_diagnostic import normalize_choice, parse_tc_cm, parse_tc_mc_pair
from summarize_real_diagnostic import bootstrap_delta, pair_stats


class RealEvalParsingTests(unittest.TestCase):
    def test_normalize_choice(self):
        self.assertEqual(normalize_choice("Counter-Clockwise"), "counterclockwise")
        self.assertEqual(normalize_choice(" Left "), "left")

    def test_parse_tempcompass_caption_matching(self):
        q = (
            "Which sentence better captures the essence of the video?\n"
            "Sentence A: The man is moving from left to right.\n"
            "Sentence B: The man is moving from right to left."
        )
        header, opts, ans = parse_tc_cm(q, "Sentence A: The man is moving from left to right.")
        self.assertEqual(header, "Which sentence better captures the essence of the video?")
        self.assertEqual(opts, ["The man is moving from left to right.", "The man is moving from right to left."])
        self.assertEqual(ans, "The man is moving from left to right.")

    def test_parse_tempcompass_mc_pair(self):
        fr = {
            "question": "What is happening to the 3D house model?\nA. being constructed\nB. being demolished",
            "answer": "A. being constructed",
        }
        rr = {
            "question": "What is happening to the 3D house model?\nA. being constructed\nB. being demolished\nC. staying the same",
            "answer": "B. being demolished",
        }
        header, opts, fa, ra = parse_tc_mc_pair(fr, rr)
        self.assertEqual(header, "What is happening to the 3D house model?")
        self.assertEqual(opts, ["being constructed", "being demolished"])
        self.assertEqual((fa, ra), ("being constructed", "being demolished"))

    def test_pair_stats_and_bootstrap_delta(self):
        rows = {
            "a": {"correct": [True, True], "loss": 0.2},
            "b": {"correct": [True, False], "loss": 0.8},
        }
        st = pair_stats(rows, ["a", "b"])
        self.assertEqual(st["pairs_correct"], 1)
        self.assertAlmostEqual(st["pair_accuracy_pct"], 50.0)
        self.assertAlmostEqual(st["clip_accuracy_pct"], 75.0)
        delta, ci = bootstrap_delta([False, False, True], [True, False, True])
        self.assertAlmostEqual(delta, 100.0 / 3.0)
        self.assertLessEqual(ci[0], delta)
        self.assertGreaterEqual(ci[1], delta)


if __name__ == "__main__":
    unittest.main()
