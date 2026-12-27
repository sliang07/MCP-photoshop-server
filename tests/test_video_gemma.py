import unittest
from unittest.mock import patch, AsyncMock
from types import SimpleNamespace
import asyncio, contextlib, tempfile
from pathlib import Path
import video_gemma as g


class GemmaTools(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tools = {}

        def add(func):
            self.tools[func.__name__] = func
            return func

        lease = SimpleNamespace(ensure=AsyncMock(), scope=lambda _: contextlib.nullcontext())
        self.engine = SimpleNamespace(queue=asyncio.Lock(), handoff=lease)
        g.register(SimpleNamespace(tool=lambda: add), self.engine)
        self.write = self.tools["draft_with_gemma"]

    async def test_reject_empty_and_busy(self):
        with patch.object(g, "worker") as worker, patch.object(g.gpu, "free_gpu_mb", return_value=12000):
            with self.assertRaises(ValueError):
                await self.write(" ")
            self.engine.handoff.ensure.assert_not_called()
            with self.assertRaises(RuntimeError):
                await self.write("A short story", kind="prose")
            worker.assert_not_called()
        self.assertFalse(self.engine.queue.locked())

    async def test_text_only_and_visual_review(self):
        reply = {"text": "Sample", "load_s": 10, "response_s": 1, "free_mib": 5000}
        with (
            patch.object(g, "worker", return_value=reply) as worker,
            patch.object(g.gpu, "free_gpu_mb", return_value=30100),
        ):
            result = await self.write("A story about a smith", kind="prose")
            self.assertEqual(result["text"], "Sample")
            self.assertEqual(result["kind"], "prose")
            self.assertIsInstance(worker.call_args.args[0], str)
            self.assertIn("smith", worker.call_args.args[0])
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "sheet.jpg"
                path.write_bytes(b"example")
                report = await g.review(
                    self.engine, dict(sheet=str(path), matching="reference"), "Check framing"
                )
                self.assertEqual(report["comment"], "Sample")
                self.assertEqual(report["critique_s"], 1)
                self.assertEqual(worker.call_args.args[0][1]["type"], "image_url")
            self.assertFalse(self.engine.queue.locked())
