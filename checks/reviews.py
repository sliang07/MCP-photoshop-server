from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageChops
import studio as s
import pixal3d_server as pix
import review


if __name__ == "__main__":
    first, second, reference, fixture = sys.argv[1:]
    info = review.render(
        pix.run_blender,
        s.source(revision=second),
        s.source(revision=first),
        pixels=384,
        steps=16,
        reference=reference,
    )
    root = Path(info["directory"])
    print(root, flush=True)
    for v in review.VIEWS:
        a, b = [Image.open(root / k / (v + ".png")).convert("RGB") for k in ["before", "after"]]
        assert ImageChops.difference(a, b).getbbox() is None, v
        assert a.getbbox()
    assert Image.open(info["turntable"]).n_frames == 16
    for style in ("solid", "pbr"):
        test = review.render(pix.run_blender, s.source(fixture, target="Buckle"), style=style, pixels=192)
        assert Image.open(test["sheet"]).getbbox()
    print("Fixed cameras identical, orbit and PBR + solid rendered")
