import asyncio, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
import httpx
import video_monitor as monitor


class LongVideo(unittest.IsolatedAsyncioTestCase):
    async def test_disconnected_socket_does_not_resubmit(self):
        client = AsyncMock()
        client._listen_for_completion.side_effect = OSError()
        client.get_history.side_effect = [httpx.ReadTimeout("once"), None, {"outputs": {"12": {}}}]
        with patch.object(monitor.asyncio, "sleep", AsyncMock()):
            result = await monitor.wait(client, object(), "orig", None)
        self.assertIn("outputs", result)
        self.assertTrue(all(c.args == ("orig",) for c in client.get_history.await_args_list))
        client.submit_workflow.assert_not_called()

    async def test_after_twenty_minutes_and_window_still_running(self):
        now = [0]
        client = AsyncMock()
        client.get_queue_status.return_value = dict(queue_running=[[0, "orig"]], queue_pending=[])
        client.get_history.side_effect = [None, None, {"outputs": {"12": {}}}]

        async def tick(t):
            now[0] += 3700

        with (
            patch.object(monitor, "time", SimpleNamespace(monotonic=lambda: now[0])),
            patch.object(monitor.asyncio, "sleep", tick),
        ):
            self.assertIn("outputs", await monitor.wait(client, None, "orig", None))
        self.assertGreater(now[0], 7200)
        client.get_queue_status.assert_awaited_once()
        client.submit_workflow.assert_not_called()

    async def test_stalled_socket_reconciled(self):
        client = AsyncMock()

        async def stall(*args, **kwargs):
            await asyncio.Event().wait()

        client._listen_for_completion.side_effect = stall
        client.get_history.return_value = {"status": {"completed": True}}
        with patch.object(monitor, "PULSE", 0.01):
            result = await monitor.wait(client, object(), "orig", None)
        self.assertTrue(result["status"]["completed"])
        client.submit_workflow.assert_not_called()

    async def test_real_failure_is_reported(self):
        client = AsyncMock()
        client._listen_for_completion.side_effect = RuntimeError("SaveVideo error")
        with self.assertRaisesRegex(RuntimeError, "SaveVideo"):
            await monitor.wait(client, object(), "orig", None)
        client.submit_workflow.assert_not_called()

    async def test_heartbeat(self):
        context = AsyncMock()
        engine = Mock(progress_context=Mock(return_value=context))
        with tempfile.TemporaryDirectory() as d, patch.object(monitor, "PULSE", 0.01):
            watch = monitor.Watch(engine, Path(d))
            async with watch as cb:
                cb(15, 20)
                for _ in range(30):
                    await asyncio.sleep(0.02)
                    if context.report_progress.await_count >= 2:
                        break
                self.assertGreaterEqual(context.report_progress.await_count, 2)
                self.assertIn("15 of 20", context.report_progress.await_args.kwargs["message"])
                state = json.loads(watch.path.read_text(encoding="utf8"))
                self.assertEqual(state["step"], 15)
                self.assertNotIn("prompt", state)
            self.assertTrue(watch.activity.done())
