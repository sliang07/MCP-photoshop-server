import tempfile, unittest, asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
import asset_core as core, studio as s, video_h3 as h, video_runtime as vr, joblog


class VideoResource(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        base = patch.object(s, "ROOT", self.root)
        base.start()
        self.addCleanup(base.stop)
        self.c = AsyncMock()
        self.c.base_url = "http://127.0.0.1:8188"
        self.c._comfyui_process = None
        self.c.is_running.return_value = False
        lease = Mock()
        lease.enabled = False
        self.e = h.Engine(self.c, lease, asyncio.Lock(), d.name, d.name)

    def test_metrics(self):
        self.assertEqual(vr.metrics([]), {"samples": 0})
        measure = vr.metrics([(1, 21000, 5000, 40), (2, 24900, 1000, 80)])
        self.assertEqual(measure["peak_used_mib"], 24900)
        self.assertEqual(measure["min_free_mib"], 1000)
        self.assertEqual(measure["mean_utilization_pct"], 60)

    async def test_defer_before_graph(self):
        for amount in (None, 1200):
            with patch.object(vr.gpu, "free_gpu_mb", return_value=amount), patch.object(vr, "check_env"):
                with self.assertRaisesRegex(RuntimeError, "VRAM"):
                    await self.e.generate(h.prepare("test"))
        self.c.start_comfyui.assert_not_awaited()
        self.c.run_workflow_and_wait.assert_not_awaited()

    async def test_preserve_busy_external(self):
        self.c.is_running.return_value = True
        self.c.get_queue_status.return_value = dict(queue_pending=[1], queue_running=[])
        with patch.object(vr.gpu, "free_gpu_mb", return_value=30000), patch.object(vr, "check_env"):
            with self.assertRaisesRegex(RuntimeError, "queued"):
                await self.e.generate(h.prepare("test"))
        self.c.free_memory.assert_not_awaited()

    async def test_oom_no_silent_retry(self):
        plan = h.prepare("test")
        graph = h.graph(plan, {}, s.uid())
        self.c.get_object_info.return_value = {n["class_type"]: {} for n in graph.values()}
        self.c.run_workflow_and_wait.side_effect = RuntimeError("CUDA out of memory")
        with patch.object(vr, "sample", return_value=None), patch.object(h.video_preflight, "validate", return_value={"valid":True}):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                await self.e.shot(plan)
        file = next((s.ROOT / "videos").glob("*/job.json"))
        result = await vr.recover(self.e, file.parent.name)
        self.assertEqual(result["status"], "oom")
        self.c.run_workflow_and_wait.assert_awaited_once()

    async def test_resume_visible_in_queue_or_on_disk(self):
        key = s.uid()
        plan = h.prepare("test")
        flow = h.graph(plan, {}, key)
        log = joblog.Run(flow, "client")
        log.write(status="running", prompt_id="id1")
        self.assertEqual(log.data["video_key"], key)
        file = h.spec(key) / "job.json"
        core.atomic(file, dict(status="check", key=key, plan=plan))
        self.c.is_running.return_value = True
        self.c.get_queue_status.return_value = dict(queue_running=[[0, "id1", flow]], queue_pending=[])
        self.assertEqual((await vr.recover(self.e, key))["status"], "queue_running")
        self.c.is_running.return_value = False
        with patch.object(h, "save_result", return_value={"file": "test.mp4"}):
            result = await vr.recover(self.e, key)
            self.assertEqual(result["status"], "complete")
        self.c.run_workflow_and_wait.assert_not_awaited()
