import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch, AsyncMock
from contextlib import asynccontextmanager
from PIL import Image, ImageDraw

import pixal3d_server as p
import sources
import studio


class CandidateTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.d = TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.root = Path(self.d.name)
        self.paths = []
        for i, box in enumerate(((20, 10, 80, 90), (45, 10, 55, 90), (0, 0, 70, 70))):
            im = Image.new("RGBA", (100, 100))
            ImageDraw.Draw(im).rectangle(box, fill="red")
            path = self.root / f"{i}.png"
            im.save(path)
            self.paths.append(str(path))

    def test_judgment_and_reference(self):
        best = sources.select(self.paths)
        self.assertEqual(best[0]["index"], 0)
        self.assertIsNotNone(best[-1]["reject"])
        self.assertEqual(sources.select(self.paths, reference=self.paths[1])[0]["index"], 1)
        self.assertEqual(sources.select(self.paths, judgments={"0": {"stand": True}})[0]["index"], 1)
        self.assertEqual(sources.select(self.paths, judgments={"1": {"brief_fit": 1}})[0]["index"], 1)
        for name, model in [
            ("detail", "qwen21"),
            ("illustration", "anima"),
            ("concept", "krea2"),
            ("experimental", "minimax_h3"),
        ]:
            self.assertEqual(sources.recommend(name, ""), model)

    def test_graph(self):
        graph_path = p.GRAPH.with_name("pixal3d_multiview.json")
        graph, views = sources.multi(graph_path, self.paths[0], {"right": self.paths[1]}, 20, True)
        self.assertEqual(set(views), {"front", "right"})
        self.assertEqual(graph["298"]["inputs"]["left"], ["401", 0])
        self.assertNotIn("right", graph["298"]["inputs"])
        p.configure(graph, "", False, "draft", 5)
        for kind, payload in views.values():
            self.assertEqual(Image.open(io.BytesIO(payload)).getpixel((0, 0)), (0, 0, 0))
        for path, confirmed in [(0, True), (1, False), (2, True)]:
            with self.assertRaises(ValueError):
                sources.multi(graph_path, self.paths[0], {"left": self.paths[path]}, 20, confirmed)
        self.assertEqual(p.load_graph()["298"]["class_type"], "Pixal3DConditioning")

    async def test_single_pause(self):
        import editing
        from mcp.server.fastmcp import FastMCP

        events = []

        class Lease:
            @asynccontextmanager
            async def scope(self, mb):
                events.append("start")
                yield
                events.append("end")

        async def convert(*args, **kwargs):
            events.append("3d")
            return []

        client = AsyncMock()
        client.base_url = "http://127.0.0.1:8188"
        client.run_workflow_and_wait.return_value = {"_cached_file_bytes": Path(self.paths[0]).read_bytes()}
        app = FastMCP("testing")
        sources.register(app, client, Lease(), convert)
        profile = {"krea2": {"model": "krea2", "default_cfg": 1.0, "available": True}}
        with (
            patch.object(studio, "ROOT", self.root),
            patch.object(editing, "model_profiles", return_value=profile),
            patch.object(editing, "build_generation_workflow", return_value={}),
        ):
            await app.call_tool(
                "concept_to_draft", dict(prompt="wooden hammer", candidates=2, allow_automatic_selection=True)
            )
        self.assertEqual(events, ["start", "3d", "end"])
        self.assertEqual(client.run_workflow_and_wait.await_count, 2)
