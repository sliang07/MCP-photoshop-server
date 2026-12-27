import tempfile
import unittest
from pathlib import Path

from PIL import Image
import pixal3d_server as pix
import asset_core as core


class Baseline(unittest.TestCase):
    def test_alpha_edges(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, 'edge.png')
            for clear in [0, 499, 500]:
                im = Image.new('RGBA', (100,100), 'red')
                alpha = Image.frombytes('L', im.size, bytes(clear) + b'\x9c' * 100 + b'\xff'*(9900-clear))
                im.putalpha(alpha)
                im.save(p)
                self.assertEqual(pix.prepare_image(p, "auto")[2], clear < 500)
                if clear:
                    self.assertFalse(pix.prepare_image(p, "alpha")[2])

    def test_path_and_code(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "Glimmer's asset.glb")
            p.write_bytes(b"model")
            code = core.import_code(p)
            compile(code, "<import>", "exec")
            self.assertIn("merge_vertices=True", code)
            self.assertIn(core.digest(p), code)
            with self.assertRaises(ValueError):
                core.local("relative.glb")

    def test_interrupted_save(self):
        import studio
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root, patch.object(studio, "ROOT", Path(root)):
            p = Path(root, 'src.glb')
            p.write_bytes(b"original")
            def interrupt(*args):
                raise RuntimeError("unexpected shutdown")
            with self.assertRaises(RuntimeError):
                studio.save_revision(interrupt, p)
            [failure] = Path(root).glob("revisions/*/revision.json")
            self.assertEqual(studio.read(failure)["state"], "failed")
            self.assertFalse(list(Path(root).rglob("best.json")))
            self.assertEqual(p.read_bytes(), b"original")
            with self.assertRaises(ValueError):
                studio.promote(failure.parent.name)

    def test_session_guard(self):
        import advisor_guard as g
        with tempfile.TemporaryDirectory() as root:
            r = Path(root)
            def request(text):
                return g.guard(dict(session_id="one", hook_event_name="UserPromptSubmit", prompt=text),r)
            def pre(sid):
                return g.guard(dict(session_id=sid, hook_event_name="PreToolUse", tool_name=g.TOOL),r)
            self.assertFalse(request("Make a final Blender asset"))
            self.assertFalse(pre("one"))
            for instruction in ["local-only", "keep everything local", "NO cloud", "don't use opus",
                                "do not send my render", "declined external reviews"]:
                self.assertTrue(request(instruction))
                self.assertTrue(request("Continue"))
                self.assertEqual(pre("one")["hookSpecificOutput"]["permissionDecision"],"deny")
                self.assertFalse(pre("two"))
                request("Allow Opus")
                self.assertFalse(pre("one"))
            self.assertEqual(g.settings({}),g.settings(g.settings({})))


class Recovery(unittest.IsolatedAsyncioTestCase):
    async def test_after_restart(self):
        import joblog, studio
        from unittest.mock import AsyncMock, Mock, patch
        with tempfile.TemporaryDirectory() as d, patch.object(studio,"ROOT",Path(d)):
            graph={"322":{"class_type":"Save3DAdvanced","inputs":{"filename_prefix":"sub/mesh"}}}
            j=joblog.Run(graph,"client")
            j.write(status="submitting")
            idle=AsyncMock()
            idle.get_queue_status.return_value={"queue_pending":[[1,"prompt",{},{"client_id":"client"}]]}
            result=await joblog.reconcile(idle,j.key,Path(d),None)
            self.assertEqual(result["prompt_id"],"prompt")
            self.assertEqual(result["status"],"queue_pending")
            idle.get_history.side_effect=TimeoutError()
            idle.get_queue_status.side_effect=TimeoutError()
            p=Path(d,"sub","mesh_00001.glb")
            p.parent.mkdir()
            p.write_bytes(b"dummy")
            read=Mock(return_value=(p,2))
            recovered=await joblog.reconcile(idle,j.key,Path(d),read)
            self.assertEqual(recovered["raw_glb_path"],str(p))
            idle.submit_workflow.assert_not_called()
            read.assert_called_once()
            p.unlink()
            j.failure(RuntimeError("CUDA out of memory"))
            self.assertEqual(joblog.jobs()[0]["status"],"oom")

    async def test_persistent_batch(self):
        import jobs,studio
        from unittest.mock import AsyncMock,patch
        import asyncio
        with tempfile.TemporaryDirectory() as d, patch.object(studio,"ROOT",Path(d)):
            handler=AsyncMock(return_value={"file":"test.png","status":"ok","seed":123})
            first=jobs.GenerationJobs(handler,persist=True)
            key=first.submit([dict(prompt="private text")])["job_id"]
            await asyncio.gather(*first._tasks.values())
            restored=jobs.GenerationJobs(handler,persist=True).status(key)
            self.assertEqual(restored["results"][0]["seed"],123)
            self.assertNotIn("private text",str(restored))
            self.assertEqual(handler.await_count,1)
