import tempfile, unittest
from pathlib import Path
import numpy as np
import cv2
import video_review as vr


class Motion(unittest.TestCase):
    def test_static_then_cut(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "hold.avi"
            w = cv2.VideoWriter(str(f), cv2.VideoWriter_fourcc(*"MJPG"), 24, (256, 160))
            for i in range(36):
                w.write(np.full((160, 256, 3), 20 if i < 18 else 240, dtype=np.uint8))
            w.release()
            data = vr.describe(f, root / "review")
            self.assertEqual(data["frames"], 36)
            self.assertEqual(len(data["keyframes"]), 9)
            self.assertEqual(data["abrupt_at"], [0.75])
            self.assertGreater(data["longest_still_seconds"], 0.50)
            self.assertTrue(Path(data["sheet"]).is_file())

    def test_reject_empty_or_mixed_targets(self):
        with self.assertRaises(ValueError):
            vr.read_clip()
        with self.assertRaises(ValueError):
            vr.read_clip("x", "y")
