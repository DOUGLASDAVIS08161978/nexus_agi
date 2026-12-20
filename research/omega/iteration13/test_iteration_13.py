import unittest
import numpy as np
from omega_iteration_13 import corrupt_cue, fit, adaptive_predict, dataset, K

class Iteration13Tests(unittest.TestCase):
    def test_quality_signal_tracks_corruption(self):
        truth = np.tile(np.arange(K), 500)
        _, q_clean = corrupt_cue(7, truth, 0.0)
        _, q_corrupt = corrupt_cue(8, truth, 1.0)
        self.assertGreater(float(q_clean.mean()), 0.7)
        self.assertLess(float(q_corrupt.mean()), 0.3)

    def test_posterior_rows_sum_to_one(self):
        biases = np.array([-2.5, -0.8, 1.2, 3.0])
        x, c, cue, y = dataset(9, 1000, biases, 0.1)
        _, local, posterior = fit(x, c, cue, y)
        self.assertTrue(np.allclose(posterior.sum(axis=1), 1.0))
        self.assertEqual(local.shape, (K,))

    def test_low_quality_falls_back_toward_global(self):
        x = np.zeros(4)
        cue = np.array([0, 1, 2, 3])
        posterior = np.eye(K)
        local = np.array([-3.0, -1.0, 1.0, 3.0])
        pred = adaptive_predict(x, cue, np.zeros(4), 0.25, local, posterior, 1.0, 1.0)
        self.assertTrue(np.allclose(pred, 0.25))

if __name__ == '__main__':
    unittest.main(verbosity=2)
