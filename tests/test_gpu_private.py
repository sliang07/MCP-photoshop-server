import unittest
from unittest.mock import patch, AsyncMock
import gpu_handoff as gpu


class PrivateContainer(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_and_id(self):
        cid = "a" * 64
        with patch.object(
            gpu, "_docker_run", side_effect=[(0, ""), (0, cid + " 127.0.0.1:21323->8080/tcp")]
        ) as call:
            target = gpu.find_llm_container()
            self.assertEqual(target, "private:" + cid + ":21323")
            self.assertIn("label=local.ninfer.handoff=1", call.call_args.args)
        with patch.object(gpu, "_docker_run", return_value=(0, "")) as call:
            gpu._pause_target(target)
            self.assertEqual(call.call_args.args, ("exec", cid, "touch", "/dev/shm/studio.pause"))
            client = AsyncMock()
            client.get.return_value.status_code = 401
            self.assertTrue(await gpu._resume_private(client, gpu._private(target)))
            self.assertEqual(call.call_args.args[0], "exec")
            self.assertEqual(client.get.await_args.args[0], "http://127.0.0.1:21323/v1/models")

    def test_never_touch_anonymous_or_external_port(self):
        for row in ("", "test 127.0.0.1:1000->8080/tcp", "a" * 64 + " 0.0.0.0:5000->8080/tcp"):
            with patch.object(gpu, "_docker_run", side_effect=[(0, ""), (0, row)]):
                self.assertIsNone(gpu.find_llm_container())
