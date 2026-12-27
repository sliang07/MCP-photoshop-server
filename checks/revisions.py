import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import studio as s
import pixal3d_server as pix
from asset_core import digest


def test(file, target):
    before = digest(file)
    first = s.save_revision(pix.run_blender, file, target=target)
    s.promote(first["revision"])
    saved = s.restore(pix.run_blender, first["revision"])
    assert saved["objects"] == first["objects"]
    assert saved["parent"] == first["revision"]
    assert digest(saved["working_file"]) == saved["sha256"]
    assert s.read(s.folder("assets", first["asset"]) / "best.json")["revision"] == first["revision"]
    assert digest(file) == before
    print("Verified", first["revision"], saved["revision"], saved["objects"], flush=True)


if __name__ == "__main__":
    test(sys.argv[1], "")
    test(sys.argv[2], "Shieldmaiden_v2")
