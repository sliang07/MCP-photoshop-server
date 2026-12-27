import json, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
import asset_core as core
import dashboard_video as dash
import studio as s


class VideoDashboard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = patch.object(s, "ROOT", Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.plan = dict(
            mode="image", quality="draft", frames=73, steps=4, width=864, height=480, prompt="CONFIDENTIAL"
        )

    def shot(self, **attributes):
        key = s.uid()
        now = time.time()
        payload = dict(
            key=key,
            status="complete",
            created=now - 5,
            updated=now,
            sha256="dummy",
            file="PRIVATE-PATH",
            plan=self.plan,
        )
        payload.update(attributes)
        core.atomic(s.folder("videos", key) / "job.json", payload)
        return key

    def test_private_progress_and_eta(self):
        self.shot(elapsed_s=28)
        self.shot(elapsed_s=30)
        self.shot(elapsed_s=70, plan=dict(self.plan, steps=20))
        key = self.shot(status="submitting")
        core.atomic(
            s.folder("jobs", s.uid()) / "job.json", dict(video_key=key, progress=[2, 4], updated=time.time())
        )
        data = dash.state()
        self.assertNotIn("CONFIDENTIAL", json.dumps(data))
        self.assertNotIn("PRIVATE-PATH", json.dumps(data))
        first = data[0]
        self.assertEqual((first["key"], first["completed"], first["total"], first["matches"]), (key, 2, 4, 2))
        self.assertAlmostEqual(first["remaining"], 24, delta=2)
        self.assertFalse(first["playable"])

    def test_bad_status_never_hides_other_clips(self):
        self.shot()
        key = self.shot(status="preparing", updated=time.time() - 7200)
        core.atomic(s.folder("jobs", s.uid()) / "job.json", dict(video_key=key, progress=3))
        bad = s.uid()
        core.atomic(s.folder("videos", bad) / "job.json", dict(key=bad))
        self.assertEqual(sorted(x["status"] for x in dash.state()), ["check", "complete"])

    def test_no_playback_of_external_or_changed_file(self):
        outside = s.ROOT / "clip.mp4"
        outside.write_bytes(b"other")
        key = self.shot(file=str(outside), sha256=core.digest(outside))
        with self.assertRaises(ValueError):
            dash.media("clip", key)
        dest = s.folder("videos", key) / "clip.mp4"
        dest.write_bytes(b"changed")
        manifest = dest.parent / "job.json"
        core.atomic(manifest, dict(s.read(manifest), file=str(dest)))
        with self.assertRaises(ValueError):
            dash.media("clip", key)
        with self.assertRaises(ValueError):
            dash.media("clip", "../" + key)
