import unittest

import numpy as np

from medvision.calibration import TemperatureScaler


class CalibrationTests(unittest.TestCase):
    def test_temperature_scaling_is_fitted_on_labels(self) -> None:
        logits = np.array(
            [
                [8.0, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                [0.0, 8.0, 0.0],
                [0.0, 0.0, 8.0],
            ]
        )
        labels = np.array([0, 1, 1, 2])

        scaler = TemperatureScaler(grid_size=80).fit(logits, labels)
        probabilities = scaler.transform(logits)

        self.assertTrue(scaler.fitted)
        self.assertGreater(scaler.temperature, 1.0)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
