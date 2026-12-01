import importlib.util
import unittest

from dms.gaze import OpenVINOGazeEstimator


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Install .[vision] for gaze geometry tests")
class GazeAdapterTests(unittest.TestCase):
    def test_forward_negative_z_vector_is_zero_centred(self):
        result = OpenVINOGazeEstimator.decode([0, 0, -2])
        self.assertAlmostEqual(result.yaw_degrees, 0)
        self.assertAlmostEqual(result.pitch_degrees, 0)
        self.assertAlmostEqual(result.vector_z, -1)

    def test_right_and_vertical_vector_become_angles(self):
        result = OpenVINOGazeEstimator.decode([1, 1, -1])
        self.assertAlmostEqual(result.yaw_degrees, 45)
        self.assertGreater(result.pitch_degrees, 0)

    def test_invalid_vector_is_rejected(self):
        for vector in ([0, 0, 0], [1, 2], [float("nan"), 0, -1]):
            with self.assertRaises(RuntimeError):
                OpenVINOGazeEstimator.decode(vector)
