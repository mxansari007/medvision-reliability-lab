import unittest

import numpy as np

from medvision.features import extract_features, feature_names


class FeatureTests(unittest.TestCase):
    def test_schema_and_values_are_deterministic(self) -> None:
        images = np.zeros((3, 8, 8, 3), dtype=np.uint8)
        images[1, :, :, 0] = 255
        images[2, 2:6, 2:6, :] = 127

        first = extract_features(images, grid_size=2, batch_size=2)
        second = extract_features(images, grid_size=2, batch_size=3)

        self.assertEqual(first.shape, (3, len(feature_names(grid_size=2))))
        np.testing.assert_allclose(first, second)
        self.assertTrue(np.isfinite(first).all())

    def test_rejects_incompatible_grid(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            extract_features(np.zeros((1, 7, 8, 3)), grid_size=2)
