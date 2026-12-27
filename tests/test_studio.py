import tempfile
import unittest
from pathlib import Path

from PIL import Image
import pixal3d_server as pix
import asset_core as core


class Baseline(unittest.TestCase):
    def test_alpha_edges(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, 'edge.png')
            for clear in [0, 499, 500]:
                im = Image.new('RGBA', (100,100), 'red')
                alpha = Image.frombytes('L', im.size, bytes(clear) + b'\x9c' * 100 + b'\xff'*(9900-clear))
                im.putalpha(alpha)
                im.save(p)
                self.assertEqual(pix.prepare_image(p, "auto")[2], clear < 500)
                if clear:
                    self.assertFalse(pix.prepare_image(p, "alpha")[2])

    def test_path_and_code(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "Glimmer's asset.glb")
            p.write_bytes(b"model")
            code = core.import_code(p)
            compile(code, "<import>", "exec")
            self.assertIn("merge_vertices=True", code)
            self.assertIn(core.digest(p), code)
            with self.assertRaises(ValueError):
                core.local("relative.glb")
