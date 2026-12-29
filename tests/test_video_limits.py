from unittest.mock import AsyncMock, patch
import tempfile, unittest
from pathlib import Path
from PIL import Image
import video_h3 as h, video_batch as b, studio as s


class Limits(unittest.IsolatedAsyncioTestCase):
    def test_real_reference_quality(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "bird.png"
            Image.new("RGB", (120, 180), "gold").save(f)
            plan = h.prepare(
                "bird",
                mode="reference",
                references=[str(f)],
                quality="final",
                width=768,
                height=1344,
                seconds=15,
                audio=True,
            )
            h.check_plan(plan)
            self.assertEqual((plan["frames"], plan["steps"], plan["model"]), (362, 20, "ref2va"))
            for change in (
                dict(width=4096),
                dict(steps=4),
                dict(frames=379),
                dict(requested_seconds=15.01),
                dict(model="fl2va"),
            ):
                with self.assertRaises(ValueError):
                    h.check_plan(dict(plan, **change))

    def test_grid(self):
        for n in (0.25, 1, 1.5, 3, 6, 14.95, 15):
            frames = h.frames_for(n)
            self.assertEqual((frames - 5) % 17, 0)
            self.assertLessEqual(frames, 362)
        for n in (True, 0, 15.001, 16, float("nan")):
            with self.assertRaises(ValueError):
                h.prepare("bird", seconds=n)

    async def test_edited_resume_before_lease(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(s, "ROOT", Path(d)),
            patch.object(b.rt, "reservation") as reserve,
        ):
            item = b.create([dict(prompt="bird", seconds=15)])
            item["shots"][0]["plan"]["frames"] = 379
            b.save(item)
            with self.assertRaisesRegex(RuntimeError, "frame count"):
                await b.execute(AsyncMock(), item)
            reserve.assert_not_called()
