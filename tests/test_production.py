"""Cheap checks around scene placement, operations and export limits."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import asset_core as core
import studio as s
import asset_library
import assembly
import critique
import finishing


class Production(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = patch.object(s, "ROOT", Path(directory.name))
        root.start()
        self.addCleanup(root.stop)
        self.asset = s.uid()

    def checkpoint(self, parent="", category="props", title="Copper-faced hammer"):
        key = s.uid()
        directory = s.folder("revisions", key)
        directory.mkdir(parents=True)
        path = directory / "checkpoint.blend"
        path.write_bytes(key.encode())
        core.atomic(
            directory / "revision.json",
            dict(
                asset=self.asset,
                revision=key,
                state="verified",
                sha256=core.digest(path),
                parent=parent,
                operation={"kind": "reduce"} if parent else None,
                objects=["Handle", "Head"],
                created=0,
            ),
        )
        core.atomic(directory / "catalog.json", dict(category=category, title=title, tags=[]))
        return key

    def test_assembly_checks_current_revision_and_file(self):
        initial = self.checkpoint()
        child = self.checkpoint(parent=initial, category="workshop demo")
        s.promote(initial)
        with self.assertRaisesRegex(ValueError, "accepted"):
            assembly.layout("forge", "auto", [dict(revision=child)])
        env, [spec] = assembly.layout("My hammer in a workshop", "auto", None)
        self.assertEqual(env, "workshop")
        self.assertEqual(spec["support"], "bench")
        self.assertFalse(spec["demo_finish"])
        self.assertEqual(spec["names"], ["Handle", "Head"])
        s.promote(child)
        env, [spec] = assembly.layout("hammer on the left", "stage", [dict(revision=child)])
        self.assertLess(spec["base"][0], 0)
        self.assertFalse(spec["demo_finish"])
        self.assertEqual(asset_library.recipe(child)["steps"], [{"kind": "reduce"}])
        path = Path(spec["path"])
        path.write_bytes(b"wrong revision")
        with self.assertRaisesRegex(ValueError, "Modified checkpoint"):
            assembly.layout("forge", "auto", [dict(revision=child)])

    def test_stage_respects_explicit_coordinates(self):
        key = self.checkpoint()
        s.promote(key)
        base = [1.5, 0.5, 0.73]
        values = dict(revision=key, base=base, rotation=[0, 15, 20], width=0.7)
        _, [spec] = assembly.layout("hammer", "stage", [values])
        self.assertEqual(spec["base"], base)
        self.assertEqual(spec["width"], 0.7)
        self.assertEqual(spec["rotation"], [0, 15, 20])
        for invalid in ({"width": 0}, {"base": [1, 2, 3, 4]}, {"rotation": [0, float("nan"), 0]}):
            with self.assertRaises(ValueError):
                assembly.layout("hammer", "stage", [dict(values, **invalid)])
        with self.assertRaises(ValueError):
            assembly.layout("hammer", "stage", [values] * 13)

    def test_edits_off_before_recording_attempt(self):
        run = Mock()
        with patch.dict(os.environ, {"STUDIO_EDITS": "0"}):
            with self.assertRaisesRegex(ValueError, "disabled"):
                finishing.edit(run, s.uid(), {"kind": "rig"})
            with self.assertRaisesRegex(ValueError, "disabled"):
                critique.correct(run, s.uid(), "ground", "floating")
        self.assertFalse(s.ROOT.joinpath("reviews").exists())
        run.assert_not_called()

    def test_export_rejects_bad_budgets_before_blender(self):
        run = Mock()
        for args in (dict(budget=0), dict(texture=900), dict(lods=4)):
            with self.assertRaises(ValueError):
                finishing.export_checked(run, s.uid(), "web_prop", **args)
        run.assert_not_called()
