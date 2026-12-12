"""Small synthetic-only inference smoke test; does not use study images/checkpoints."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import torch
except Exception:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestSyntheticInference(unittest.TestCase):
    def test_small_unet_checkpoint_load_and_prediction(self):
        from image_phenotyping.revision_segmentation_runner_seed42_allmodels import build_model
        from image_phenotyping.segmentation_inference import load_model, predict_mask

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            image_path = root / "synthetic.png"
            checkpoint_path = root / "synthetic_state.pth"
            # Synthetic RGB image; no user or study image is read.
            synthetic = np.zeros((32, 32, 3), dtype=np.uint8)
            synthetic[6:26, 6:26] = (100, 50, 100)
            Image.fromarray(synthetic, mode="RGB").save(image_path)

            model = build_model("unet", base=2)
            torch.save(model.state_dict(), checkpoint_path)
            loaded, device = load_model(checkpoint_path, "unet", 2, "cpu")
            rgb, mask, prob = predict_mask(loaded, image_path, device, (32, 32), 0.5)

            self.assertEqual(rgb.shape, (32, 32, 3))
            self.assertEqual(mask.shape, (32, 32))
            self.assertEqual(prob.shape, (32, 32))
            self.assertTrue(np.isfinite(prob).all())


if __name__ == "__main__":
    unittest.main()
