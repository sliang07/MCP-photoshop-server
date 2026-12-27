import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import studio
import studio_requests as ar
import pixal3d_server as pix


class ApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_stage_and_execute(self):
        with tempfile.TemporaryDirectory() as d, patch.object(studio, "ROOT", Path(d)):
            p = Path(d, "img.png")
            p.write_bytes(b"before")

            async def generate(image_path):
                return image_path

            handlers = {"image_to_3d": generate}

            def submit():
                return ar.stage("image_to_3d", "approved work", dict(image_path=str(p)), generate)["key"]

            key = submit()
            with self.assertRaises(PermissionError):
                await ar.execute(key, handlers)
            ar.decide(key, "declined")
            with self.assertRaises(PermissionError):
                await ar.execute(key, handlers)
            key = submit()
            ar.decide(key, "approved")
            p.write_bytes(b"after")
            with self.assertRaises(ValueError):
                await ar.execute(key, handlers)
            key = submit()
            ar.decide(key, "approved")
            self.assertEqual(await ar.execute(key, handlers), str(p))
            with self.assertRaises(PermissionError):
                await ar.execute(key, handlers)

    async def test_mcp_stage(self):
        with tempfile.TemporaryDirectory() as d, patch.object(studio, "ROOT", Path(d)):
            response = await pix.app.call_tool(
                "studio_approval",
                dict(
                    action="stage",
                    tool="concept_to_draft",
                    arguments=dict(prompt="private subject"),
                    label="Test job",
                ),
            )
            data = json.loads(response[0].text)
            self.assertEqual(data["state"], "pending")
            self.assertNotIn("private", str(data))
            self.assertEqual(data["summary"]["model"], "krea2")
