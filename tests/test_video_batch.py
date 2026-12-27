from unittest.mock import patch, AsyncMock
import tempfile, unittest
from contextlib import asynccontextmanager
from pathlib import Path
import video_batch as batch, studio as s, asset_core as core


class Batches(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = patch.object(s, "ROOT", Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.engine = AsyncMock()
        self.events = []

        @asynccontextmanager
        async def lease(engine):
            self.events.append("pause")
            try:
                yield {"scope": 1}
            finally:
                self.events.append("restore")

        for name, value in (
            ("reservation", lease),
            ("idle", AsyncMock(return_value=True)),
            ("release", AsyncMock(return_value=True)),
        ):
            mock = patch.object(batch.rt, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    async def test_one_pause_and_no_replay(self):
        shots = [dict(prompt="A", seed=1), dict(prompt="B", seed=2)]
        info = batch.create(shots)

        async def shot(plan, key=None):
            self.events.append(plan["seed"])
            p = s.folder("videos", key)
            p.mkdir(parents=True)
            f = p / "clip.mp4"
            f.write_bytes(key.encode())
            data = dict(status="complete", key=key, file=str(f), sha256=core.digest(f))
            core.atomic(p / "job.json", data)
            return data

        self.engine.shot.side_effect = shot
        result = await batch.execute(self.engine, info)
        await batch.execute(self.engine, info)
        self.assertEqual(self.events, ["pause", 1, 2, "restore"])
        self.assertEqual(result["status"], "complete")
        self.assertNotIn("prompt", str(batch.report(result)))
        self.assertEqual(len({i["key"] for i in result["shots"]}), 2)

    async def test_failure_retains_plan(self):
        info = batch.create([dict(prompt="A"), dict(prompt="B")])
        self.engine.shot.side_effect = TimeoutError()
        with self.assertRaises(RuntimeError):
            await batch.execute(self.engine, info)
        with self.assertRaises(RuntimeError):
            await batch.execute(self.engine, info)
        self.engine.shot.assert_awaited_once()
        saved = s.read(s.folder("shot_lists", info["key"]) / "run.json")
        self.assertEqual(saved["shots"][1]["status"], "pending")
        self.assertEqual(self.events, ["pause", "restore"])

    def test_reject_entire_list_before_gpu(self):
        with self.assertRaises(ValueError):
            batch.create([dict(prompt="OK"), dict(prompt="")])
        self.assertFalse((s.ROOT / "shot_lists").exists())
