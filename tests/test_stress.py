import unittest

import numpy as np

from medvision.stress import box_blur, gaussian_noise


class StressTests(unittest.TestCase):
    def test_noise_is_seeded_and_bounded(self) -> None:
        images = np.full((2, 8, 8, 3), 127, dtype=np.uint8)
        first = gaussian_noise(images, sigma=0.1, seed=3)
        second = gaussian_noise(images, sigma=0.1, seed=3)

        np.testing.assert_allclose(first, second)
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertLessEqual(float(first.max()), 1.0)

    def test_blur_preserves_shape(self) -> None:
        images = np.zeros((1, 8, 8, 3), dtype=np.uint8)
        images[:, 4, 4, :] = 255
        blurred = box_blur(images)

        self.assertEqual(blurred.shape, images.shape)
        self.assertGreater(float(blurred[:, 3:6, 3:6].sum()), 0.0)
