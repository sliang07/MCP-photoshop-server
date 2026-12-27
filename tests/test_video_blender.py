from pathlib import Path
from unittest.mock import patch
import tempfile, unittest
from PIL import Image
import studio as s
import video_blender as renderer


class BlenderInput(unittest.TestCase):
    def test_camera_and_hash(self):
        def run(code, path, destination, scene, cam, frame, w, h, n):
            self.assertIn("use_scripts=False", code)
            self.assertEqual((scene, cam, frame), ("Shop", "Cam", 17))
            Image.new("RGB", (w, h), "red").save(destination)

        with tempfile.TemporaryDirectory() as tmp, patch.object(s, "ROOT", Path(tmp)):
            path = Path(tmp, "shop.blend")
            path.write_bytes(b"before")
            result = renderer.render(run, scene_path=str(path), scene="Shop", camera="Cam", frame=17)
            self.assertTrue(Path(result["render"]).exists())
            self.assertEqual(path.read_bytes(), b"before")

            def changed(*args):
                run(*args)
                path.write_bytes(b"after")

            with self.assertRaisesRegex(ValueError, "changed"):
                renderer.render(changed, scene_path=str(path), scene="Shop", camera="Cam", frame=17)

    def test_choose_one_source(self):
        with self.assertRaises(ValueError):
            renderer.render(None)
        with self.assertRaises(ValueError):
            renderer.render(None, scene_path="file", revision="ambiguous")
