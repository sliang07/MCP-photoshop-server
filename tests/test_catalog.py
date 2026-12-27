import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import asset_core as core
import studio as s
import asset_library as library


class Memory(unittest.TestCase):
    def test_rebuild_and_preferences(self):
        with tempfile.TemporaryDirectory() as d, patch.object(s, "ROOT", Path(d)):
            asset = s.uid()

            def create():
                key = s.uid()
                folder = s.folder("revisions", key)
                folder.mkdir(parents=True)
                f = folder / "checkpoint.blend"
                f.write_bytes(key.encode())
                core.atomic(
                    folder / "revision.json",
                    dict(
                        revision=key,
                        state="verified",
                        sha256=core.digest(f),
                        note="Forged hammer",
                        asset=asset,
                        created=0,
                    ),
                )
                return key

            key, rejected = create(), create()
            s.promote(key)
            library.rebuild()
            (Path(d) / "catalog-index.json").unlink()
            self.assertEqual(library.search("hammer")[0]["revision"], key)
            with self.assertRaises(ValueError):
                library.memory("observation", "props", "weak", rejected)
            with self.assertRaises(ValueError):
                library.memory("preference", "props", "invented", rejected, True)
            library.memory("failure", "props", "too cropped", rejected)
            library.memory("preference", "props", "retain copper", confirmed=True)
            library.memory("observation", "props", "good reference", key)
            self.assertEqual(len(library.recall("", "props")), 3)
            s.promote(rejected)
            self.assertEqual(len(library.recall("", "props")), 2)
            self.assertEqual(library.search("hammer")[0]["revision"], rejected)
            self.assertEqual(library.recall("copper", "props")[0]["kind"], "preference")
