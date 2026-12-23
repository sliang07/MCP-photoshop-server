import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

import server
from editing import MAX_STYLE_REFERENCES, model_profiles, png_bytes
from session import SessionManager
from test_editing import node_info

LORA = "krea2_style_reference.safetensors"
STYLE_NODES = ("ModelSamplingFlux", "TextEncodeQwenImageEditPlus", "FluxKontextMultiReferenceLatentMethod", "ConditioningZeroOut")


def style_info():
    info = node_info()
    info["LoraLoaderModelOnly"] = {"input": {"required": {"lora_name": [["other.safetensors", f"krea/{LORA}"]]}}}
    info.update({name: {} for name in STYLE_NODES})
    return info


class Krea2StyleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = AsyncMock()
        self.client.get_object_info.return_value = style_info()
        self.client.upload_image.side_effect = lambda data, name: name
        self.run = AsyncMock(return_value=png_bytes(Image.new("RGB", (64, 32), "red")))
        for name, value in (("comfy", self.client), ("sessions", SessionManager()), ("run_workflow", self.run)):
            p = patch.object(server, name, value)
            p.start()
            self.addCleanup(p.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.style = str(self.tmp / "style.png")
        Image.new("RGBA", (40, 20), (0, 0, 255, 0)).save(self.style)

    async def test_reference_builds_the_style_graph(self):
        result = await server.generate_image("a fox", width=64, height=32, seed=7,
                                             style_reference_paths=[self.style, self.style], style_strength=0.7)
        self.assertIn("2 style reference(s) at strength 0.7", result[0].text)
        graph = self.run.await_args.args[0]
        nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
        self.assertEqual((nodes["LoraLoaderModelOnly"]["lora_name"], nodes["LoraLoaderModelOnly"]["strength_model"]), (f"krea/{LORA}", 0.7))
        encoder = nodes["TextEncodeQwenImageEditPlus"]
        self.assertEqual(encoder["prompt"], "a fox")
        uploaded = [call.args[1] for call in self.client.upload_image.await_args_list]
        self.assertEqual([graph[encoder[f"image{i}"][0]]["inputs"]["image"] for i in (1, 2)], uploaded)
        self.assertNotIn("image3", encoder)
        sampler = nodes["KSampler"]
        self.assertEqual((sampler["steps"], sampler["cfg"], sampler["sampler_name"], sampler["seed"]), (8, 1.0, "euler", 7))
        self.assertEqual(graph[sampler["model"][0]]["class_type"], "ModelSamplingFlux")
        self.assertEqual((nodes["ModelSamplingFlux"]["width"], nodes["EmptyLatentImage"]["height"]), (64, 32))

    async def test_transparent_reference_is_flattened_on_white(self):
        await server.generate_image("a fox", style_reference_paths=[self.style])
        with Image.open(io.BytesIO(self.client.upload_image.await_args.args[0])) as sent:
            self.assertEqual((sent.mode, sent.getpixel((0, 0))), ("RGB", (255, 255, 255)))

    async def test_without_a_reference_the_graph_is_unchanged(self):
        await server.generate_image("a fox", seed=1)
        kinds = {n["class_type"] for n in self.run.await_args.args[0].values()}
        self.assertFalse(kinds & {"LoraLoaderModelOnly", *STYLE_NODES})
        self.client.upload_image.assert_not_awaited()

    async def test_bad_options_fail_before_comfyui_starts(self):
        text = str(self.tmp / "notes.txt")
        Path(text).write_text("not an image")
        cases = [({"model": "qwen21", "style_reference_paths": [self.style]}, "model='krea2' only"),
                 ({"style_reference_paths": [self.style] * (MAX_STYLE_REFERENCES + 1)}, "at most 3"),
                 ({"style_reference_paths": [str(self.tmp / "missing.png")]}, "Cannot read style reference"),
                 ({"style_reference_paths": [text]}, "Cannot read style reference"),
                 ({"style_reference_paths": [self.style], "style_strength": 0}, "above 0"),
                 ({"style_strength": 0.7}, "needs style_reference_paths")]
        for options, message in cases:
            with self.subTest(message=message, options=options):
                self.assertIn(message, (await server.generate_image("a fox", **options))[0].text)
                for tool in (server.batch_generate_tool, server.submit_generation_job):
                    out = (await tool([{"prompt": "ok"}, {"prompt": "a fox", **options}]))[0].text
                    self.assertIn("Job 1: ", out)
                    self.assertIn(message, out)
        self.client.start_comfyui.assert_not_awaited()
        self.run.assert_not_awaited()

    async def test_missing_lora_or_node_is_reported_not_ignored(self):
        for remove, missing in (("LoraLoaderModelOnly", LORA), ("ModelSamplingFlux", "ModelSamplingFlux")):
            with self.subTest(missing=missing):
                info = style_info()
                del info[remove]
                self.client.get_object_info.return_value = info
                out = await server.generate_image("a fox", style_reference_paths=[self.style])
                self.assertIn("style references are unavailable", out[0].text)
                self.assertIn(missing, out[0].text)
                self.run.assert_not_awaited()
                profile = model_profiles(info, "generation")["krea2"]
                self.assertTrue(profile["available"])
                self.assertFalse(profile["style_reference"]["available"])
        self.assertTrue(model_profiles(style_info(), "generation")["krea2"]["style_reference"]["available"])

    async def test_batch_applies_the_style_per_job(self):
        self.client.batch_run_workflows.return_value = [
            {"history": {"_cached_file_bytes": png_bytes(Image.new("RGB", (8, 8)))}, "error": None} for _ in range(3)]
        out = await server.batch_generate_tool([{"prompt": "plain"}, {"prompt": "styled", "style_reference_paths": self.style},
                                                {"prompt": "anime", "model": "anima"}], export_dir=str(self.tmp / "out"))
        graphs = self.client.batch_run_workflows.await_args.args[0]
        self.assertEqual([any(n["class_type"] == "LoraLoaderModelOnly" for n in g.values()) for g in graphs], [False, True, False])
        records = json.loads(out[0].text)["results"]
        self.assertEqual((records[1]["style_references"], records[1]["style_strength"]), (1, 1.0))
        self.assertNotIn("style_references", records[0])


if __name__ == "__main__":
    unittest.main()
