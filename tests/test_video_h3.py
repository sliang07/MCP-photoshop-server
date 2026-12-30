import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import video_h3 as h


class H3Graph(unittest.TestCase):
    def test_video_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "0123456789abcdef_00001_.mp4"
            source.write_bytes(b"original")
            info = dict(width=768, height=1344, seconds=8)
            with patch.dict(os.environ, GLIMMER_VIDEO_DIR=""):
                self.assertIsNone(h.publish_clip(source, info))
            with patch.dict(os.environ, GLIMMER_VIDEO_DIR=str(base / "Videos")):
                entry = Path(h.publish_clip(source, info))
                self.assertTrue(entry.samefile(source))
                self.assertEqual(entry.parent.parent, base / "Videos")
                self.assertRegex(entry.parent.name, r"^\d{4}-\d{2}$")
                self.assertIn("768x1344 - 8.00s - 0123456789ab", entry.name)
                self.assertEqual(h.publish_clip(source, info), str(entry))
                entry.unlink()
                entry.write_bytes(b"other")
                with self.assertLogs(level="WARNING"):
                    self.assertIsNone(h.publish_clip(source, info))
                self.assertEqual(entry.read_bytes(), b"other")
                self.assertEqual(source.read_bytes(), b"original")

    def test_configs_and_grid(self):
        for secs, n in ((0.9, 22), (1.5, 39), (3, 73), (5, 124)):
            data = h.prepare("test", seconds=secs, seed=42)
            self.assertEqual(data["frames"], n)
        flow = h.graph(data, {}, "abc")
        self.assertEqual(flow["6"]["inputs"]["noise_seed"], 42)
        self.assertEqual(flow["7"]["inputs"]["steps"], 4)
        self.assertEqual(flow["21"]["inputs"]["lora_name"], h.MODELS["turbo"])
        self.assertNotIn("audio", flow["11"]["inputs"])
        self.assertEqual(flow["12"]["class_type"], "SaveVideo")
        final = h.graph(h.prepare("test", quality="final", audio=True), {}, "abc", False)
        self.assertNotIn("21", final)
        self.assertEqual(final["7"]["inputs"]["steps"], 20)
        self.assertIn("audio", final["11"]["inputs"])

    def test_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "src.png")
            Image.new("RGB", (600, 900), "red").save(p)
            data = h.prepare("test", "reference", references=[str(p), str(p)])
            g = h.graph(data, data["inputs"], "id")
            self.assertEqual(g["1"]["inputs"]["unet_name"], h.MODELS["ref2va"])
            self.assertNotIn("21", g)
            self.assertEqual(g["7"]["inputs"]["steps"], 12)
            self.assertIn("ref_images.ref_image_1", g["4"]["inputs"])
            d = h.prepare("test", "image", first_frame=str(p), last_frame=str(p))
            self.assertIn("last_frame", h.graph(d, d["inputs"], "a")["4"]["inputs"])
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                h.inputs(d, Path(tmp))

    def test_bad_inputs(self):
        for kwargs in (
            dict(width=804),
            dict(seed=-1),
            dict(seconds=0),
            dict(mode="text", references=["p"]),
            dict(mode="image"),
            dict(mode="reference"),
        ):
            with self.assertRaises(ValueError):
                h.prepare("test", **kwargs)

    def test_ambiguous_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "video", "Studio")
            p.mkdir(parents=True)
            for n in range(2):
                (p / f"key_{n}.mp4").touch()
            with self.assertRaises(ValueError):
                h.save_result(Path(tmp, "key"), Path(tmp), h.prepare("test"))
