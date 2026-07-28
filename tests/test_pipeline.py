import tempfile
import unittest
from pathlib import Path

import numpy as np

from medvision.pipeline import AuditConfig, run_audit


def synthetic_split(samples_per_class: int, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    labels = np.repeat(np.arange(9), samples_per_class)
    images = generator.normal(
        loc=labels[:, None, None, None] * 18 + 35,
        scale=12,
        size=(len(labels), 8, 8, 3),
    )
    return np.clip(images, 0, 255).astype(np.uint8), labels[:, None]


class PipelineTests(unittest.TestCase):
    def test_end_to_end_audit_writes_traceable_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "synthetic.npz"
            train_images, train_labels = synthetic_split(10, seed=1)
            validation_images, validation_labels = synthetic_split(5, seed=2)
            test_images, test_labels = synthetic_split(5, seed=3)
            np.savez_compressed(
                archive_path,
                train_images=train_images,
                train_labels=train_labels,
                val_images=validation_images,
                val_labels=validation_labels,
                test_images=test_images,
                test_labels=test_labels,
            )
            output = root / "audit"
            config = AuditConfig(
                train_limit=None,
                validation_limit=None,
                test_limit=None,
                grid_size=2,
                max_iterations=150,
                calibration_grid_size=40,
                ece_bins=5,
                clusters=3,
            )

            metrics = run_audit(
                data_path=archive_path,
                output_dir=output,
                config=config,
                verify_data_md5=False,
            )

            self.assertEqual(
                set(metrics["variants"]),
                {"unweighted", "class_weight_balanced"},
            )
            for filename in (
                "metrics.json",
                "explanations.json",
                "run_manifest.json",
                "report.md",
            ):
                self.assertTrue((output / filename).exists())
