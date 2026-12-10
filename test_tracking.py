import unittest

import numpy as np
import torch

from experiment import scene
from motion_head import add_residual, features
from tracking import geometry_answer, track


class MotionEvidenceTests(unittest.TestCase):
    def test_reversing_frames_flips_evidence(self):
        for seed in [0, 2, 8]:
            clip, directions, _ = scene(seed)
            with self.subTest(seed=seed):
                self.assertEqual(track(clip[::-1]), list(reversed(track(clip))))
                np.testing.assert_allclose(features(clip), -np.array(features(clip[::-1])), atol=1e-12)
                self.assertEqual(geometry_answer(track(clip), directions), directions[1])

    def test_option_order_and_missing_motion(self):
        clip, directions, _ = scene(0)
        logits = torch.zeros(1,2)
        for choices in [("circle", "square"), directions]:
            still = np.repeat(clip[:1], 8, axis=0)
            self.assertTrue(torch.equal(add_residual(logits, [still], choices, np.eye(3)), logits))
        score = add_residual(logits, [clip], directions, np.eye(3))
        self.assertTrue(torch.equal(score.flip(-1), add_residual(logits, [clip], directions[::-1], np.eye(3))))
        self.assertTrue(torch.equal(logits, add_residual(logits, [clip], ["circle","square"], np.eye(3))))


if __name__ == "__main__":
    unittest.main()
