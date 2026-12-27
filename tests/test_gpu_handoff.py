"""The LLM/ComfyUI GPU handoff, with Docker, the GPU and both servers simulated."""
import asyncio
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

import gpu_handoff
from comfy_client import ComfyUIClient
from gpu_handoff import FileLock, GpuHandoff, StateFile
from jobs import GenerationJobs
import server


class HandoffCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.events = []
        self.container = "llm-id"
        self.running = True
        self.free = 2000
        self.activity = "throughput | running 0"
        self.stop_result = (0, "")
        self.stop_delay = 0

        def docker(*args, timeout=30):
            if args[0] == "stop":
                self.events.append("stop")
                time.sleep(self.stop_delay)   # the LLM still answers while it shuts down
                self.running = self.stop_result[0] != 0
                self.free = 2000 if self.running else 31000
                return self.stop_result
            if args[0] == "start":
                self.events.append("start")
                self.running = True
                return 0, ""
            raise AssertionError(f"Unexpected docker call: {args}")

        async def close(comfy, abandon=False):
            self.events.append("abandon" if abandon else "close")

        for name, value in {
            "find_llm_container": lambda: self.container if self.running else None,
            "is_container_running": lambda container: self.running,
            "free_gpu_mb": lambda: self.free,
            "last_activity_line": lambda container: self.activity,
            "_docker_run": docker,
            "start_watchdog": lambda path, token: self.events.append(
                "watchdog" if StateFile(path).read()["token"] == token else "watchdog without state"),
            "close_comfyui": close,
            "wait_for_gpu_release": AsyncMock(),
            "FOREGROUND_QUIET": 0,
            "is_llm_ready": AsyncMock(side_effect=lambda client: self.running),
        }.items():
            patcher = patch.object(gpu_handoff, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.comfy = Mock(spec=ComfyUIClient)
        self.handoff = GpuHandoff(self.comfy, self.folder)
        self.handoff.enabled = True

    def assert_returned(self):
        """The LLM runs, no state is left behind and another process could take the GPU."""
        self.assertTrue(self.running)
        self.assertIsNone(self.handoff.state_file.read())
        other = FileLock(self.handoff.lock.path)
        self.assertTrue(other.try_acquire())
        other.release()

    def tool(self, body=None, need=18000):
        @self.handoff.tool(need)
        async def generate(prompt="x"):
            await self.handoff.ensure()   # what ComfyUIClient.start_comfyui() calls
            self.events.append("generate")
            if body is not None:
                await body()
            return ["image"]
        return generate


class SwapTests(HandoffCase):
    async def test_llm_is_paused_for_the_tool_and_ready_before_it_returns(self):
        result = await self.tool()()
        self.assertEqual(self.events, ["watchdog", "stop", "generate", "close", "start"])
        self.assertEqual(result[0], "image")
        self.assertIn("running again", result[1].text)
        self.assert_returned()

    async def test_no_pause_when_memory_is_free_or_no_llm_runs(self):
        self.free = 20000
        self.assertEqual(await self.tool()(), ["image"])
        self.free, self.running = 31000, False
        self.assertEqual(await self.tool()(), ["image"])
        self.assertEqual(self.events, ["generate", "generate"])

    async def test_defer_when_insufficient(self):
        self.running = False
        with self.assertRaisesRegex(RuntimeError,"No shared"):
            await self.tool()()
        self.running = True
        with patch.object(gpu_handoff, "free_gpu_mb", return_value=1600), patch.object(gpu_handoff,"RELEASE_ATTEMPTS", 0):
            with self.assertRaisesRegex(RuntimeError,"after pause"):
                await self.tool()()
        await asyncio.gather(*self.handoff._finishing)
        self.assertNotIn("generate",self.events)
        self.assert_returned()

    async def test_disabled_handoff_never_touches_the_container(self):
        self.handoff.enabled = False
        self.assertEqual(await self.tool()(), ["image"])
        self.assertEqual(self.events, ["generate"])
        self.assertFalse(self.handoff.lock.path.exists())

    async def test_invalid_request_fails_before_the_llm_is_paused(self):
        @self.handoff.tool(18000)
        async def rejects():
            raise ValueError("bad input")

        with self.assertRaises(ValueError):
            await rejects()
        self.assertEqual(self.events, [])

    async def test_status_check_outside_a_generation_tool_does_not_pause(self):
        await self.handoff.ensure()
        self.assertEqual(self.events, [])

    async def test_llm_returns_after_a_generation_error(self):
        async def fail():
            raise RuntimeError("out of memory")

        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            await self.tool(fail)()
        self.assertEqual(self.events[-2:], ["close", "start"])
        self.assert_returned()

    async def test_llm_returns_when_the_client_cancels_or_times_out(self):
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.sleep(60)

        task = asyncio.create_task(self.tool(hang)())
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.gather(*self.handoff._finishing)
        self.assertEqual(self.events[-2:], ["abandon", "start"])
        self.assert_returned()

    async def test_llm_returns_when_cancelled_while_it_is_still_stopping(self):
        self.stop_delay = 0.4
        task = asyncio.create_task(self.tool()())
        while "stop" not in self.events:
            await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.gather(*self.handoff._finishing)
        await asyncio.sleep(self.stop_delay)
        self.assertNotIn("generate", self.events)
        self.assertEqual(self.events[-1], "start")
        self.assert_returned()

    async def test_parallel_tools_share_one_pause(self):
        async def work():
            await asyncio.sleep(0.05)

        generate = self.tool(work)
        await asyncio.gather(generate(), generate(), generate())
        self.assertEqual(self.events, ["watchdog", "stop"] + ["generate"] * 3 + ["close", "start"])
        self.assert_returned()

    async def test_busy_llm_is_left_alone(self):
        ticks = iter(range(10 ** 6))
        with patch.object(gpu_handoff, "last_activity_line", lambda c: f"throughput {next(ticks)} | running 1"), \
                patch.object(gpu_handoff, "LLM_HANDOFF_BUSY_WAIT", 0):
            with self.assertRaisesRegex(RuntimeError, "still answering another request"):
                await self.tool()()
        await asyncio.gather(*self.handoff._finishing)
        self.assertEqual(self.events, [])
        self.assert_returned()

    async def test_failed_stop_generates_nothing_and_keeps_the_llm(self):
        self.stop_result = (1, "daemon error")
        with self.assertRaisesRegex(RuntimeError, "could not be paused"):
            await self.tool()()
        await asyncio.gather(*self.handoff._finishing)
        self.assertNotIn("generate", self.events)
        self.assert_returned()

    async def test_waits_for_another_mcp_process(self):
        other = FileLock(self.handoff.lock.path)
        self.assertTrue(other.try_acquire())
        with patch.object(gpu_handoff, "LLM_HANDOFF_LOCK_WAIT", 0):
            with self.assertRaisesRegex(RuntimeError, "Another MCP session"):
                await self.tool()()
        self.assertEqual(self.events, [])
        other.release()
        await asyncio.gather(*self.handoff._finishing)
        await self.tool()()
        self.assert_returned()

    async def test_takes_over_a_pause_left_by_a_dead_process(self):
        self.running = False
        self.handoff.state_file.write({"token": "old", "container": "llm-id", "stopped_at": 0})
        await self.tool()()
        self.assertEqual(self.events, ["watchdog", "generate", "close", "start"])
        self.assert_returned()


class BackgroundJobTests(HandoffCase):
    def manager(self):
        async def run_item(item, index, *options):
            async with self.handoff.scope(18000):   # the nested batch tool
                await self.handoff.ensure()
                self.events.append(item["prompt"])
            return {"status": "ok"}

        return GenerationJobs(run_item, server._job_gpu_session)

    async def test_one_pause_covers_every_image(self):
        manager = self.manager()
        with patch.object(server, "handoff", self.handoff), patch.object(gpu_handoff, "BACKGROUND_QUIET", 0):
            report = manager.submit([{"prompt": "first"}, {"prompt": "second"}])
            await asyncio.gather(*manager._tasks.values())
        self.assertEqual(self.events, ["watchdog", "stop", "first", "second", "close", "start"])
        self.assertEqual(manager.status(report["job_id"])["status"], "completed")
        self.assert_returned()

    async def test_job_reports_why_it_could_not_start(self):
        manager = self.manager()
        self.stop_result = (1, "daemon error")
        with patch.object(server, "handoff", self.handoff), patch.object(gpu_handoff, "BACKGROUND_QUIET", 0):
            report = manager.submit([{"prompt": "first"}])
            await asyncio.gather(*manager._tasks.values())
        status = manager.status(report["job_id"])
        self.assertEqual((status["status"], status["finished"]), ("failed", 0))
        self.assertIn("could not be paused", status["error"])
        self.assertEqual(manager.cancel(report["job_id"])["status"], "failed")

    async def test_cancel_while_waiting_for_a_quiet_llm(self):
        manager = self.manager()
        with patch.object(server, "handoff", self.handoff), patch.object(gpu_handoff, "BACKGROUND_QUIET", 0.5):
            report = manager.submit([{"prompt": "first"}])
            await asyncio.sleep(0.1)
            self.assertEqual(manager.cancel(report["job_id"])["status"], "cancelled")
            await asyncio.gather(*manager._tasks.values())
        await asyncio.gather(*self.handoff._finishing)
        self.assertEqual(self.events, [])   # the LLM is not paused for a job that no longer exists
        self.assertEqual(manager.status(report["job_id"])["status"], "cancelled")
        self.assertEqual(manager._tasks, {})
        self.assert_returned()


class WatchdogTests(HandoffCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.path = self.folder / "state.json"
        self.lock = FileLock(self.folder / "handoff.lock")
        StateFile(self.path).write({"token": "t", "container": "llm-id", "stopped_at": 0})
        self.running = False

    async def test_waits_while_the_owner_lives_then_restores_when_it_dies(self):
        self.assertTrue(self.lock.try_acquire())
        task = asyncio.create_task(gpu_handoff.watch(self.path, "t", poll=0.01))
        await asyncio.sleep(0.1)
        self.assertEqual(self.events, [])
        self.lock.release()   # what the operating system does when the owner dies
        self.assertEqual(await asyncio.wait_for(task, 5), "restored")
        self.assertEqual(self.events, ["close", "start"])
        self.assert_returned()

    async def test_owner_that_died_while_the_llm_was_still_stopping(self):
        self.running = True
        asyncio.get_running_loop().call_later(0.4, setattr, self, "running", False)
        self.assertEqual(await asyncio.wait_for(gpu_handoff.watch(self.path, "t", poll=0.01), 5), "restored")
        await asyncio.sleep(0.5)
        self.assertEqual(self.events, ["close", "start"])
        self.assert_returned()

    async def test_restores_when_the_owner_hangs(self):
        self.assertTrue(self.lock.try_acquire())
        self.addCleanup(self.lock.release)
        with patch.object(gpu_handoff, "HEARTBEAT_STALE", -1):
            self.assertEqual(await asyncio.wait_for(gpu_handoff.watch(self.path, "t", poll=0.01), 5), "restored")
        self.assertEqual(self.events, ["close", "start"])

    async def test_ends_quietly_after_a_normal_finish_or_a_newer_handoff(self):
        self.assertEqual(await gpu_handoff.watch(self.path, "older token", poll=0.01), "finished")
        StateFile(self.path).clear()
        self.assertEqual(await gpu_handoff.watch(self.path, "t", poll=0.01), "finished")
        self.assertEqual(self.events, [])


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    def test_only_a_gpu_container_on_the_port_counts(self):
        devices = {"web": "null", "llm": '[{"Capabilities":[["gpu"]]}]'}

        def docker(*args, timeout=30):
            return (0, "web\nllm") if args[0] == "ps" else (0, devices[args[-1]])

        with patch.object(gpu_handoff, "_docker_run", docker):
            self.assertEqual(gpu_handoff.find_llm_container(), "llm")
            devices["llm"] = "null"
            self.assertIsNone(gpu_handoff.find_llm_container())
        with patch.object(gpu_handoff, "_docker_run", return_value=(-1, "engine stopped")):
            self.assertIsNone(gpu_handoff.find_llm_container())

    async def test_notices_a_request_that_began_after_the_last_log_line(self):
        started = time.monotonic()

        def activity(container):   # logged late, then finished
            elapsed = time.monotonic() - started
            return "tick 2 | running 0" if elapsed > 1.5 else "tick 1 | running 1" if elapsed > 0.5 else "tick 0 | running 0"

        with patch.object(gpu_handoff, "last_activity_line", activity):
            await asyncio.wait_for(gpu_handoff.wait_until_idle("id", 1.5, 20), 15)
        self.assertGreater(time.monotonic() - started, 2.5)

    async def test_frozen_log_line_does_not_look_busy_forever(self):
        with patch.object(gpu_handoff, "last_activity_line", return_value="throughput | running 1"), \
                patch.object(gpu_handoff, "LOG_TICK_STALE", 0.5):
            await asyncio.wait_for(gpu_handoff.wait_until_idle("id", 0, 10), 5)

    def test_importing_the_server_leaves_the_handoff_off(self):
        self.assertFalse(server.handoff.enabled)
        self.assertEqual(server.comfy.before_start, server.handoff.ensure)

    def test_job_need_follows_its_largest_model(self):
        self.assertEqual(server._jobs_need_mb([{"prompt": "a", "model": "anima"}, {"prompt": "b"}]),
                         gpu_handoff.NEED_MB["krea2"])
        self.assertEqual(server._jobs_need_mb("not a list"), 0)


class CloseComfyTests(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_queued_work_then_closes_a_verified_process(self):
        comfy = ComfyUIClient()
        self.addAsyncCleanup(comfy.close)
        comfy.get_queue_status = AsyncMock(side_effect=[
            {"queue_running": [1], "queue_pending": []}, {"queue_running": [], "queue_pending": []}])
        comfy._find_listening_pid = Mock(return_value=77)
        comfy._get_process_identity = Mock(return_value="created")
        comfy.kill_comfyui = AsyncMock()
        with patch.object(gpu_handoff.asyncio, "sleep", AsyncMock()):
            await gpu_handoff.close_comfyui(comfy)
        self.assertEqual(comfy.get_queue_status.await_count, 2)
        self.assertEqual(comfy._adopted_pid, 77)
        comfy.kill_comfyui.assert_awaited_once()

    async def test_unverified_process_is_unloaded_but_not_closed(self):
        comfy = ComfyUIClient()
        self.addAsyncCleanup(comfy.close)
        comfy.get_queue_status = AsyncMock(return_value={"queue_running": [], "queue_pending": []})
        comfy._find_listening_pid = Mock(return_value=77)
        comfy._get_process_identity = Mock(return_value=None)
        comfy.kill_comfyui, comfy.free_memory = AsyncMock(), AsyncMock()
        await gpu_handoff.close_comfyui(comfy)
        comfy.kill_comfyui.assert_not_awaited()
        comfy.free_memory.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
