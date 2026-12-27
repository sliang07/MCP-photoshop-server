"""Local checks for the Claude Code Pixal3D tools. No GPU or ComfyUI server needed."""
import base64
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

import pixal3d_server as pix


class Pixal3DTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "a test image.png"
        self.image = Image.new("RGBA", (8, 8), (10, 20, 30, 255))
        self.image.save(self.source)

    def test_graph_is_pixal_only(self):
        graph = pix.load_graph()
        self.assertEqual([n["inputs"]["unet_name"] for n in graph.values()
                          if n["class_type"] == "UNETLoader"], ["pixal3d_int8_convrot.safetensors"])
        self.assertEqual(graph["322"]["class_type"], "Save3DAdvanced")
        self.assertIn("Pixal3DConditioning", {n["class_type"] for n in graph.values()})
        pix.configure(graph, "test.png", False, "high", None)
        self.assertEqual(graph["94"]["inputs"]["target_resolution"], 1536)
        self.assertEqual(graph["288"]["inputs"]["value"], 4096)
        self.assertFalse(graph["248"]["inputs"]["switch"])
        self.assertEqual(graph["241"]["inputs"]["drop_small_components"], 0.03)
        pix.configure(graph, "test.png", False, "high", None, 0)
        self.assertEqual(graph["241"]["inputs"]["drop_small_components"], 0)

    def test_alpha_and_opaque_inputs(self):
        with self.assertRaisesRegex(ValueError, "no transparency"):
            pix.prepare_image(self.source, "alpha")
        self.assertTrue(pix.prepare_image(self.source, "auto")[2])
        self.image.paste((1, 1, 1, 0), (0, 0, 8, 2))
        self.image.save(self.source)
        name, data, cutout = pix.prepare_image(self.source, "auto")
        self.assertFalse(cutout)
        self.assertTrue(name.endswith(".png"))
        with Image.open(io.BytesIO(data)) as uploaded:
            self.assertEqual(uploaded.tobytes(), self.image.tobytes())
        self.assertTrue(pix.prepare_image(self.source, "remove")[2])
        with patch.object(pix, "INPUT", self.root):
            self.assertEqual(pix.prepare_image(self.source, "alpha"), (self.source.name, None, False))
        self.image.putalpha(0)
        self.image.save(self.source)
        with self.assertRaisesRegex(ValueError, "entirely transparent"):
            pix.prepare_image(self.source, "auto")

    def test_background_is_removed_unless_the_image_is_a_real_cutout(self):
        self.image.putalpha(252)   # Qwen 2.1's idea of opaque
        self.image.save(self.source)
        self.assertTrue(pix.prepare_image(self.source, "auto")[2])
        with self.assertRaisesRegex(ValueError, "no transparency"):
            pix.prepare_image(self.source, "alpha")
        self.image.putpixel((0, 0), (1, 1, 1, 0))   # one stray clear pixel is no cut-out either
        self.image.save(self.source)
        self.assertTrue(pix.prepare_image(self.source, "auto")[2])
        self.assertFalse(pix.prepare_image(self.source, "alpha")[2])

    def test_only_large_separate_pieces_raise_a_warning(self):
        sound = pix.describe_parts([348709, 736, 94, 8, 5])   # the example axe
        self.assertEqual(sound, {"parts": 5, "largest_part_percent": 99.8})
        backdrop = pix.describe_parts([281654, 67372, 451, 8])   # a helmet with its backdrop built in
        self.assertEqual(backdrop["largest_part_percent"], 80.6)
        self.assertIn("2 large separate pieces", backdrop["warning"])

    def test_preview_combines_four_views(self):
        def blender(code, glb, folder, level):
            for name in ("front", "right", "back", "left"):
                Image.new("RGBA", (512, 512), (200, 0, 0, 255)).save(Path(folder, name + ".png"))
            return 'Blender 5.3\nPIXAL3D_REPORT {"faces": [90, 10]}\nBlender quit'
        with patch.object(pix, "run_blender", side_effect=blender):
            path, report = pix.preview_model(self.root / "model.glb", True)
        self.assertEqual((path.name, report), ("model_preview.jpg", {"faces": [90, 10]}))
        with Image.open(path) as sheet:
            self.assertEqual(sheet.size, (1024, 1024))
            for spot in ((256, 256), (768, 256), (256, 768), (768, 768)):
                self.assertGreater(sheet.getpixel(spot)[0], 180)
        with patch.object(pix, "run_blender", side_effect=lambda *args: blender(*args)[:11]):
            with self.assertRaises(RuntimeError):
                pix.preview_model(self.root / "model.glb", True)

    def test_leveling_changes_only_the_rotation(self):
        def glb(doc):
            text = json.dumps(doc).encode()
            text += b" " * (-len(text) % 4)
            mesh = struct.pack("<2I", 8, 0x4E4942) + b"mesh1234"
            return struct.pack("<4s4I", b"glTF", 2, 20 + len(text) + len(mesh), len(text), 0x4E4F534A) + text + mesh
        path = self.root / "model.glb"
        path.write_bytes(glb({"nodes": [{"mesh": 0}], "meshes": ["same"]}))
        pix.rotate_glb(path, [0.1, 0, 0, 0.995])
        data = path.read_bytes()
        magic, version, total, size, kind = struct.unpack_from("<4s4I", data)
        self.assertEqual((magic, version, total, size % 4, kind), (b"glTF", 2, len(data), 0, 0x4E4F534A))
        self.assertEqual(json.loads(data[20:20 + size]),
                         {"nodes": [{"mesh": 0, "rotation": [0.1, 0, 0, 0.995]}], "meshes": ["same"]})
        self.assertEqual(data[20 + size:], struct.pack("<2I", 8, 0x4E4942) + b"mesh1234")
        self.assertEqual([f.name for f in self.root.glob("model*")], ["model.glb"])
        with self.assertRaisesRegex(ValueError, "layout"):   # already rotated: never stack a second turn
            pix.rotate_glb(path, [0, 0, 0, 1])
        self.assertEqual(path.read_bytes(), data)

    def test_unrelated_and_missing_results(self):
        history = {"outputs": {"322": {"3d": [
            {"type": "output", "subfolder": "3d/Pixal3D", "filename": "stale_00001.glb"}
        ]}}}
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            pix.read_result(history, "3d/Pixal3D/current")
        with self.assertRaisesRegex(RuntimeError, "did not return"):
            pix.read_result({}, "3d/Pixal3D/current")

    async def test_external_image_to_draft(self):
        fake_glb = self.root / "output.glb"
        fake_glb.write_bytes(b"raw")
        picture = self.root / "output_preview.jpg"
        picture.write_bytes(b"jpeg")
        with patch.object(pix, "missing_files", return_value=[]), \
             patch.object(pix.comfy, "upload_image", AsyncMock(return_value="uploaded.png")) as upload, \
             patch.object(pix.comfy, "run_workflow_and_wait", AsyncMock()) as run, \
             patch.object(pix, "read_result", return_value=(fake_glb, 12)), \
             patch.object(pix, "preview_model", return_value=(picture, {"faces": [12]})) as preview, \
             patch.object(pix, "rotate_glb") as rotate, \
             patch.object(pix, "save_project") as blender:
            text, image = await pix.image_to_3d(str(self.source), quality="draft", seed=5)
            rotate.assert_not_called()
            preview.assert_called_once_with(fake_glb, True)
            turn = {"faces": [12], "degrees": 7.9, "rotation": [0.07, 0, 0, 0.998]}
            preview.return_value = (picture, turn)
            level = await pix.image_to_3d(str(self.source), quality="draft", seed=5, drop_parts_below=0)
            rotate.assert_called_once_with(self.root / "output_leveled.glb", turn["rotation"])
            self.assertEqual(fake_glb.read_bytes(), b"raw")
            self.assertTrue((self.root / "output_leveled.recipe.json").exists())
            self.assertEqual(json.loads(level[0].text)["leveled_degrees"], 7.9)
            self.assertEqual(run.await_args.args[0]["241"]["inputs"]["drop_small_components"], 0)
            preview.side_effect = RuntimeError("no graphics driver")
            failed = await pix.image_to_3d(str(self.source), quality="draft", seed=5)
        out = json.loads(text.text)
        self.assertEqual((out["preview_path"], out["parts"]), (str(picture), 1))
        self.assertNotIn("warning", out)
        self.assertEqual(base64.b64decode(image.data), b"jpeg")
        self.assertEqual(len(failed), 1)   # a failed preview still returns the finished model
        self.assertIn("no graphics driver", json.loads(failed[0].text)["preview_error"])
        self.assertEqual(json.loads(failed[0].text)["glb_path"], str(fake_glb))
        self.assertEqual((upload.await_count, run.await_count), (3, 3))
        self.assertNotIn("leveled_degrees", out)
        graph = run.await_args_list[0].args[0]
        self.assertEqual(graph["122"]["inputs"]["image"], "uploaded.png")
        self.assertTrue(graph["248"]["inputs"]["switch"])
        self.assertEqual(graph["288"]["inputs"]["value"], 2048)
        self.assertEqual(graph["94"]["inputs"]["target_resolution"], 1024)
        self.assertEqual(graph["3"]["inputs"]["seed"], pix.load_graph()["3"]["inputs"]["seed"] + 5)
        self.assertEqual(pix.load_graph()["288"]["inputs"]["value"], 4096)
        self.assertEqual(out["glb_path"], str(fake_glb))
        blender.assert_not_called()

    async def test_requires_local_absolute_path(self):
        for path in ("photo.jpg", r"\\computer\share\photo.png", "http://example.com/photo.png"):
            with self.assertRaisesRegex(ValueError, "absolute local"):
                await pix.image_to_3d(path)

    async def test_part_limit_must_be_a_sensible_percentage(self):
        for limit in (-1, 51):
            with self.assertRaisesRegex(ValueError, "between 0 and 50"):
                await pix.image_to_3d(str(self.source), drop_parts_below=limit)
