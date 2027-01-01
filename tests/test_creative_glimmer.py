import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import creative_glimmer as g

MODEL = "muse-glimmer-1.5-30b-uncensored"


class Writer(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sent, self.model, self.finish, self.text = [], MODEL, "stop", "Sample text."
        real = httpx.AsyncClient
        transport = httpx.MockTransport(self.serve)
        for p in (patch.object(g.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw)),
                  patch.object(g, "connection", return_value=("http://127.0.0.1:11434", "k")),
                  patch.object(g, "system_prompt", lambda task, _: "GUIDE" if task.endswith("_prompt") else None)):
            p.start()
            self.addCleanup(p.stop)

    def serve(self, request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=dict(data=[dict(id=self.model, max_model_len=65536)]))
        self.sent.append(json.loads(request.content))
        return httpx.Response(200, json=dict(choices=[dict(finish_reason=self.finish, message=dict(content=self.text))]))

    async def test_effort_follows_task_and_can_be_overridden(self):
        self.assertEqual(set(g.EFFORT), set(g.Task.__args__))
        self.assertEqual(set(g.EFFORT), set(g.DIRECTION))
        for task, effort in g.EFFORT.items():
            result = await g.write(task, "A lighthouse")
            self.assertEqual((self.sent[-1]["reasoning_effort"], result["effort"]), (effort, effort))
        await g.write("scene", "A lighthouse", effort="high")
        self.assertEqual(self.sent[-1]["reasoning_effort"], "high")

    async def test_guide_only_for_prompts_and_fence_removed(self):
        self.text = "```\nA red boat.\n```"
        self.assertEqual((await g.write("image_prompt", "A boat"))["text"], "A red boat.")
        self.assertEqual([m["role"] for m in self.sent[-1]["messages"]], ["system", "user"])
        await g.write("scene", "A boat")
        self.assertEqual([m["role"] for m in self.sent[-1]["messages"]], ["user"])

    async def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            draft, out = Path(d) / "draft.md", Path(d) / "new.md"
            draft.write_text("The ferry sailed on Tuesday.", encoding="utf8")
            result = await g.write("check", "Ferry runs Monday", str(draft), str(out))
            self.assertIn("sailed on Tuesday", self.sent[-1]["messages"][0]["content"])
            self.assertEqual(Path(result["saved_to"]).read_text(encoding="utf8"), "Sample text.\n")
            count = len(self.sent)
            for bad in (str(out), "relative.md", str(Path(d) / "x.py"), str(Path(d) / "none" / "x.md")):
                with self.assertRaises(ValueError):
                    await g.write("story", "A boat", save_to=bad)
            self.assertEqual(len(self.sent), count)

    async def test_refuses_other_model_and_cut_off_reply(self):
        self.finish = "length"
        with self.assertRaises(RuntimeError):
            await g.write("scene", "A boat")
        self.model = "gemma4"
        with self.assertRaisesRegex(RuntimeError, "not Glimmer"):
            await g.write("scene", "A boat")
        with self.assertRaises(ValueError):
            await g.write("scene", "  ")


class Connection(unittest.TestCase):
    def test_session_token_only_goes_to_loopback(self):
        with tempfile.TemporaryDirectory() as d:
            key = Path(d) / "key.txt"
            key.write_text("shared\n")
            for url, expected in (("http://127.0.0.1:50123", ("http://127.0.0.1:50123", "session")),
                                  ("", None), ("https://api.anthropic.com", None),
                                  ("http://127.0.0.1.evil.test:80", None), ("http://127.0.0.1@evil.test:80", None)):
                env = dict(ANTHROPIC_BASE_URL=url, ANTHROPIC_AUTH_TOKEN="session", LLM_API_KEY_FILE=str(key))
                with patch.dict(os.environ, env):
                    self.assertEqual(g.connection(), expected or (f"http://127.0.0.1:{g.config.LLM_HANDOFF_PORT}", "shared"))
