import os, time, tempfile, unittest
from pathlib import Path
from copy import deepcopy
import studio_prompt_gate as gate
import video_guard as guard


class Routing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = 'import urllib.request\nurl="http://127.0.0.1:8188/prompt"\nkind="SaveVideo"\nurllib.request.urlopen(url)'
        self.payload = dict(
            prompt={"1": {"class_type": "MiniMaxH3ReferenceToVideo"}, "2": {"class_type": "SaveVideo"}},
            client_id="client",
        )

    def run_guard(self, command):
        event = dict(
            hook_event_name="PreToolUse",
            tool_name="Bash",
            tool_input=dict(command=command, run_in_background=True),
            cwd=str(self.root),
        )
        return guard.check(event).get("hookSpecificOutput", {}).get("permissionDecision")

    def test_background_helper(self):
        (self.root / "demo film.py").write_text(self.raw, encoding="utf8")
        for cmd in [
            'python "demo film.py"',
            self.raw,
            "curl -X POST http://localhost:8188/prompt -d @graph.json",
        ]:
            self.assertEqual(self.run_guard(cmd), "deny")
        for cmd in [
            "curl http://localhost:8188/queue",
            "ffprobe demo.mp4",
            "curl http://localhost:8188/prompt",
            "python check.py",
        ]:
            self.assertIsNone(self.run_guard(cmd))

    def test_idempotent(self):
        s = {"hooks": {"PreToolUse": [{"matcher": "other"}]}, "theme": "dark"}
        self.assertEqual(guard.settings(s), guard.settings(guard.settings(s)))
        self.assertEqual(len(s["hooks"]["PreToolUse"]), 1)

    def test_gate(self):
        self.assertFalse(gate.gate(self.payload, self.root))
        with gate.permit(self.payload, self.root):
            changed = deepcopy(self.payload)
            changed["client_id"] = "other"
            self.assertFalse(gate.gate(changed, self.root))
            self.assertTrue(gate.gate(deepcopy(self.payload), self.root))
            self.assertFalse(gate.gate(deepcopy(self.payload), self.root))
        self.assertNotIn("studio_permit", self.payload)
        self.assertFalse(list(self.root.iterdir()))

    def test_timestamp_rounding(self):
        for skew, accepted in [(0.03, True), (-120, False), (3600, False)]:
            with gate.permit(self.payload, self.root):
                stamp = time.time() + skew
                os.utime(self.root / self.payload["studio_permit"], (stamp, stamp))
                self.assertEqual(bool(gate.gate(deepcopy(self.payload), self.root)), accepted)

    def test_stills_and_aborts(self):
        image = deepcopy(self.payload)
        image["prompt"]["2"]["class_type"] = "SaveImage"
        self.assertEqual(gate.gate(image, self.root), image)
        with self.assertRaises(TimeoutError), gate.permit(self.payload, self.root):
            raise TimeoutError
        self.assertFalse(list(self.root.iterdir()))
