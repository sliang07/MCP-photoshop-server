from pathlib import Path
from unittest.mock import patch
import tempfile, unittest
import video_story as vs, studio as s


class Story(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = patch.object(s, "ROOT", Path(d.name))
        root.start()
        self.addCleanup(root.stop)

    def test_cut_and_continuation(self):
        data = vs.make(
            [dict(prompt="A"), dict(prompt="B"), dict(prompt="C", transition="cut")], brief="Studio", seed=123
        )
        self.assertEqual(data["expected_frames"], 218)
        self.assertEqual([e["start_frame"] for e in data["shots"]], [0, 73, 145])
        self.assertEqual([e["plan"]["seed"] for e in data["shots"]], [123, 124, 125])
        self.assertEqual(data["shots"][1]["plan"]["prompt"], "Studio B")
        self.assertEqual(s.read(vs.directory(data["key"]) / "run.json")["status"], "planned")
        with self.assertRaises(ValueError):
            vs.assemble(data)

    def test_require_opening(self):
        with self.assertRaises(ValueError):
            vs.make([dict(prompt="A", transition="continue")])
        with self.assertRaises(ValueError):
            vs.make([dict(prompt="A"), dict(prompt="B", first_frame="unwanted")])
        with self.assertRaises(ValueError):
            vs.make([dict(prompt="A", transition="missing")])
