import unittest

import numpy as np

from medvision.data import ImageSplit, stratified_limit


class DataTests(unittest.TestCase):
    def test_stratified_limit_is_reproducible_and_keeps_classes(self) -> None:
        images = np.arange(90 * 4 * 4 * 3, dtype=np.int64).reshape(90, 4, 4, 3)
        labels = np.repeat(np.arange(9), 10)
        split = ImageSplit(images=images, labels=labels)

        first = stratified_limit(split, 45, seed=17)
        second = stratified_limit(split, 45, seed=17)

        np.testing.assert_array_equal(first.images, second.images)
        self.assertEqual(set(first.labels.tolist()), set(range(9)))
        self.assertEqual(len(first.labels), 45)
