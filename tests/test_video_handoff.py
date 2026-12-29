import asyncio, tempfile, unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
import gpu_handoff as g
import comfy_client, video_runtime as rt


class VideoHandoff(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = Mock(spec=comfy_client.ComfyUIClient)
        self.h = g.GpuHandoff(self.c, Path(tmp.name))
        self.h.enabled = True

    async def test_always_pause_with_high_free_and_restore(self):
        cid = "private:" + ("b" * 64) + ":9876"
        with (
            patch.object(g, "video_target", return_value=cid),
            patch.object(g, "free_gpu_mb", return_value=31000),
            patch.object(g, "_docker_run", return_value=(0, "")),
            patch.object(g, "wait_until_idle", AsyncMock()),
            patch.object(g, "_pause_target", return_value=(0, "")) as pause,
            patch.object(g, "start_watchdog"),
            patch.object(g, "give_back", AsyncMock(return_value=True)) as back,
            patch.object(g, "confirmed_paused", return_value=True) as confirm,
        ):
            async with self.h.scope(29000, video=True) as lease:
                await self.h.ensure()
                self.assertEqual("private", await g.verify_video_scope())
                self.assertIsNotNone(self.h.state_file.read())
                confirm.return_value = False
                with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
                    await g.verify_video_scope()
            pause.assert_called_once_with(cid)
            back.assert_awaited_once()
            self.assertIn("running again", lease.report)
        with self.assertRaisesRegex(RuntimeError, "required"):
            await g.verify_video_scope()

    async def test_no_worker_still_reserved(self):
        with (
            patch.object(g, "video_target", return_value=None),
            patch.object(g, "free_gpu_mb", return_value=31000),
        ):
            async with self.h.scope(29000, video=True):
                await self.h.ensure()
                self.assertEqual("no model", await g.verify_video_scope())
                with self.assertRaises(RuntimeError):
                    async with self.h.scope(29000, video=True):
                        pass

    async def test_parallel_video_cannot_join_an_active_scope(self):
        import contextvars

        async def competing(video):
            async with self.h.scope(2000, video=video):
                await self.h.ensure()

        with (
            patch.object(g, "video_target", return_value=None),
            patch.object(g, "free_gpu_mb", return_value=31000),
        ):
            async with self.h.scope(29000, video=True):
                await self.h.ensure()
                for flag in (True, False):
                    task = contextvars.Context().run(asyncio.create_task, competing(flag))
                    with self.assertRaisesRegex(RuntimeError, "overlap"):
                        await task
                self.assertTrue(self.h._exclusive_video)
        self.assertFalse(self.h._exclusive_video)

    async def test_new_worker_cancels_submit(self):
        with (
            patch.object(g, "video_target", side_effect=[None, "new-id"]),
            patch.object(g, "free_gpu_mb", return_value=31000),
        ):
            async with self.h.scope(29000, video=True):
                await self.h.ensure()
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    await g.verify_video_scope()

    async def test_unknown_and_multiple(self):
        for rows in [
            "id foo 0.0.0.0:11434->8080/tcp",
            "id glimmer15 0.0.0.0:11434->8080/tcp\nid2 claude-local-ninfer 127.0.0.1:5555->8080/tcp",
        ]:
            with patch.object(g, "_docker_run", return_value=(0, rows)), self.assertRaises(RuntimeError):
                g.video_target()

    async def test_disabled_with_free_vram(self):
        self.h.enabled = False
        self.c._comfyui_process = None
        self.c.is_running.return_value = False
        e = Mock(client=self.c, handoff=self.h, queue=asyncio.Lock())
        with (
            patch.object(g, "free_gpu_mb", return_value=31000),
            patch.object(rt, "check_env"),
            self.assertRaisesRegex(RuntimeError, "VRAM handoff"),
        ):
            async with rt.reservation(e):
                self.fail()
        self.c.start_comfyui.assert_not_called()

    async def test_unreserved_client_has_no_http_access(self):
        client = Mock(session=AsyncMock(), base_url="http://127.0.0.1:8188")
        flow = {"1": {"class_type": "MiniMaxH3ImageToVideo"}, "2": {"class_type": "SaveVideo"}}
        with self.assertRaisesRegex(RuntimeError, "required"):
            await comfy_client.ComfyUIClient.submit_workflow(client, flow)
        client.session.post.assert_not_called()
