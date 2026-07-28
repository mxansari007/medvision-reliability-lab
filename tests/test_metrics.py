import unittest

import numpy as np

from medvision.metrics import classification_panel


class MetricsTests(unittest.TestCase):
    def test_panel_includes_reliability_and_selective_metrics(self) -> None:
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array(
            [
                [0.9, 0.1],
                [0.6, 0.4],
                [0.2, 0.8],
                [0.7, 0.3],
            ]
        )

        panel = classification_panel(
            labels,
            probabilities,
            class_names=("negative", "positive"),
            ece_bins=4,
        )

        self.assertAlmostEqual(panel["accuracy"], 0.75)
        self.assertIn("brier_score", panel)
        self.assertIn("reliability_bins", panel)
        self.assertEqual(len(panel["selective_prediction"]), 4)
