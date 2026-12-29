from pathlib import Path
from unittest.mock import AsyncMock, patch
import tempfile, unittest, asyncio
import video_h3 as video
import video_preflight as pre
import studio


class Preflight(unittest.IsolatedAsyncioTestCase):
    def test_literals(self):
        opt = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "auto"}]}]
        self.assertTrue(pre._literal(opt, "auto"))
        for bad in ({"key": "auto"}, None, "wrong"):
            self.assertFalse(pre._literal(opt, bad))
        self.assertFalse(pre._literal(["INT", {"max": 100}], True))
        self.assertFalse(pre._literal(["FLOAT"], float("nan")))
        self.assertFalse(pre._literal([["model.safetensors"]], "unknown"))

    def test_invalid_output(self):
        p = video.prepare("test")
        flow = video.graph(p, {}, "shot")
        for field in ("format", "codec"):
            for invalid in (None, {}, {"key": "auto"}):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "SaveVideo." + field):
                    with patch.dict(flow["12"]["inputs"], {field: invalid}):
                        pre.validate(flow, p, {}, "shot")
        with self.assertRaisesRegex(ValueError, "prefix"):
            pre.validate(flow, p, {}, "other")

    async def test_failed_before_sampling(self):
        c = AsyncMock()
        p = video.prepare("brass bird")
        flow = video.graph(p, {}, "test")
        c.get_object_info.return_value = {n["class_type"]: {} for n in flow.values()}
        flow["12"]["inputs"]["format"] = {"key": "auto"}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(studio, "ROOT", Path(d)),
            patch.object(video, "graph", return_value=flow),
            patch.object(video.runtime, "sample", return_value=None),
        ):
            engine = video.Engine(c, None, asyncio.Lock(), d, d)
            with self.assertRaisesRegex(RuntimeError, "SaveVideo.format"):
                await engine.shot(p)
            c.run_workflow_and_wait.assert_not_awaited()
            info = studio.read(next((Path(d) / "videos").glob("*/job.json")))
            self.assertEqual(info["status"], "failed")
