import asyncio
import json
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from mcp.server.fastmcp import FastMCP
from PIL import Image
from safetensors.numpy import save_file

import studio
import video_batch
import video_h3 as h
import video_lora
import video_runtime


class VideoLoRA(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for target, name, value in [
            (h.config, "COMFYUI_MAIN", str(self.base / "main.py")),
            (studio, "ROOT", self.base / "projects"),
        ]:
            change = patch.object(target, name, value)
            change.start()
            self.addCleanup(change.stop)
        self.root = self.base / "models"
        self.loras = self.root / "loras"
        (self.loras / "test").mkdir(parents=True)
        diffusion = self.root / "diffusion_models"
        diffusion.mkdir()
        for family in ("ref2va", "fl2va"):
            save_file({"blocks.0.proj.weight": np.zeros((3, 4))}, diffusion / h.MODELS[family])
        self.ref = self.loras / "test" / "bird_ref2va.safetensors"
        save_file(
            {
                "lora_unet_blocks_0_proj.lora_down.weight": np.ones((2, 4)),
                "lora_unet_blocks_0_proj.lora_up.weight": np.ones((3, 2)),
            },
            self.ref,
        )
        self.name = str(self.ref.relative_to(self.loras))
        self.fl = "style_FL2VA.safetensors"
        for name in (self.fl, h.MODELS["turbo"]):
            save_file(
                {
                    "diffusion_model.blocks.0.proj.lora_A.weight": np.ones((1, 4)),
                    "diffusion_model.blocks.0.proj.lora_B.weight": np.ones((3, 1)),
                },
                self.loras / name,
            )
        self.pic = self.base / "bird.png"
        Image.new("RGB", (128, 128), "yellow").save(self.pic)

    def test_catalog_and_bad_shapes(self):
        (self.loras / "bad.safetensors").write_bytes(b"bad header")
        save_file(
            {
                "blocks.0.proj.lora_A.weight": np.ones((2, 5)),
                "blocks.0.proj.lora_B.weight": np.ones((3, 2)),
            },
            self.loras / "wrong.safetensors",
        )
        found = {row["name"]: row["modes"] for row in video_lora.catalog(self.root, h.MODELS)}
        self.assertEqual(
            found,
            {self.name: ["reference"], self.fl: ["text", "image"], h.MODELS["turbo"]: ["text", "image"]},
        )
        for bad in (
            "bad.safetensors",
            "wrong.safetensors",
            str(self.ref),
            "../outside.safetensors",
            "nope",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                h.prepare("bird", lora=bad)

    def test_reference_lora(self):
        for quality, steps in (("draft", 12), ("final", 20)):
            plan = h.prepare(
                "bird",
                "reference",
                quality,
                references=[str(self.pic)],
                lora=self.ref.relative_to(self.loras).as_posix().upper(),
                lora_strength=0.75,
            )
            h.check_plan(plan)
            g = h.graph(plan, plan["inputs"], "test")
            self.assertEqual(
                g["23"]["inputs"], dict(model=["20", 0], lora_name=self.name, strength_model=0.75)
            )
            self.assertEqual(g["22"]["inputs"]["model"], ["23", 0])
            for node in ("5", "7"):
                self.assertEqual(g[node]["inputs"]["model"], ["22", 0])
            self.assertNotIn("21", g)
            self.assertEqual(g["7"]["inputs"]["steps"], steps)
            self.assertEqual(
                video_runtime.summary({"plan": plan}), dict(lora=self.name, lora_strength=0.75)
            )

    def test_turbo_and_no_lora(self):
        turbo = h.MODELS["turbo"]
        for spec, count in (({}, 1), (dict(lora=turbo), 1), (dict(lora=self.fl), 2)):
            g = h.graph(h.prepare("bird", **spec), {}, "key", sage=False)
            self.assertEqual(sum(n["class_type"] == "LoraLoaderModelOnly" for n in g.values()), count)
        self.assertEqual(g["23"]["inputs"]["model"], ["21", 0])
        self.assertEqual(g["23"]["inputs"]["strength_model"], 1.0)
        plan = h.prepare(
            "bird", "image", "final", first_frame=str(self.pic), lora=self.fl, lora_strength=-0.5
        )
        self.assertEqual(h.graph(plan, plan["inputs"], "k", False)["23"]["inputs"]["model"], ["1", 0])
        with self.assertRaisesRegex(ValueError, "draft"):
            h.prepare("bird", quality="final", lora=turbo)
        old = h.prepare("bird", quality="final")
        self.assertNotIn("lora", old)
        h.check_plan(old)

    def test_invalid_settings(self):
        with self.assertRaisesRegex(ValueError, "reference mode"):
            h.prepare("bird", lora=self.name)
        with self.assertRaisesRegex(ValueError, "text or image"):
            h.prepare("bird", mode="reference", references=[str(self.pic)], lora=self.fl)
        with self.assertRaisesRegex(ValueError, "Specify lora"):
            h.prepare("bird", lora_strength=0.5)
        for bad in (True, "strong", float("nan"), float("inf"), -101, 101):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "strength"):
                h.prepare("bird", lora=self.fl, lora_strength=bad)

    async def test_change_detected_before_batch_pause(self):
        info = video_batch.create([dict(prompt="bird", lora=self.fl, lora_strength=0.8)])
        report = video_batch.report(info)["shots"][0]
        self.assertEqual((report["lora"], report["lora_strength"]), (self.fl, 0.8))
        p = self.loras / self.fl
        os.utime(p, (1000000000, 1000000000))
        with patch.object(video_runtime, "reservation") as reserve:
            with self.assertRaisesRegex(RuntimeError, "LoRA changed"):
                await video_batch.execute(AsyncMock(), info)
            reserve.assert_not_called()

    async def test_generation_uses_managed_reservation(self):
        events = []

        @asynccontextmanager
        async def reserve(engine):
            events.append("pause")
            try:
                yield {}
            finally:
                events.append("restore")

        plan = h.prepare(
            "mechanical bird", "reference", references=[str(self.pic)], lora=self.name, lora_strength=0.7
        )
        client = AsyncMock()
        client.get_object_info.return_value = {
            n["class_type"]: {} for n in h.graph(plan, plan["inputs"], "k").values()
        }

        async def submit(flow, **kw):
            self.assertEqual(events, ["pause"])
            self.assertEqual(flow["23"]["inputs"]["lora_name"], self.name)
            events.append("submit")
            return {"_prompt_id": "id"}

        client.run_workflow_and_wait.side_effect = submit
        app = FastMCP("test-video")
        h.register(app, client, None, asyncio.Lock(), self.base, self.base)
        tools = {item.name: item for item in await app.list_tools()}
        fields = tools["generate_video"].inputSchema["properties"]
        self.assertEqual(fields["lora"]["default"], "")
        self.assertEqual(fields["lora_strength"]["default"], 1.0)
        with (
            patch.object(video_runtime, "reservation", reserve),
            patch.object(video_runtime, "sample", return_value=None),
            patch.object(h.video_preflight, "validate", return_value={"valid": True}),
            patch.object(h, "save_result", return_value=dict(file=str(self.base / "clip.mp4"))),
            patch.object(
                h.video_review, "describe", return_value=dict(sheet="", mean_change=1, warnings=[])
            ),
        ):
            result = await app.call_tool(
                "generate_video",
                dict(
                    prompt="mechanical bird",
                    mode="reference",
                    references=[str(self.pic)],
                    lora=self.name,
                    lora_strength=0.7,
                ),
            )
            result = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        self.assertEqual(events, ["pause", "submit", "restore"])
        self.assertEqual((result["lora"], result["lora_strength"]), (self.name, 0.7))
        self.assertEqual(
            video_runtime.summary(studio.read(h.spec(result["key"]) / "job.json"))["lora"], self.name
        )
