"""Run with Python checks/import_baseline.py <output dir> <GLB> ..."""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asset_core as core
import pixal3d_server as pix
from PIL import Image, ImageChops, ImageStat


ORIGINAL = pix.run_blender


def measure(src, folder, mode):
    path = folder / (mode + ".glb")
    shutil.copyfile(src, path)
    extra = """
report.update(vertices=len(obj.data.vertices), triangles=len(faces), meshes=len(scene.objects),
              uv=len(obj.data.uv_layers), normals=obj.data.has_custom_normals,
              links=[len(m.node_tree.links) for m in obj.data.materials], bounds=list(obj.dimensions))
"""
    runner = ORIGINAL

    def compare(code, *args):
        code = code.replace("with open(os.path.join(folder", extra + "\nwith open(os.path.join(folder")
        if mode == "default":
            code = code.replace(", merge_vertices=True", "")
        return runner(code, *args)

    from types import FunctionType

    preview = FunctionType(pix.preview_model.__code__, dict(vars(pix), run_blender=compare))
    sheet, data = preview(path, False)
    data["components"] = len(data["faces"])
    data["faces"] = data["faces"][:5]
    return sheet, data


def main(out, src):
    src = Path(src)
    folder = Path(out, src.stem)
    folder.mkdir(exist_ok=True, parents=True)
    pair = [measure(src, folder, m) for m in ("default", "merged")]
    (a, old), (b, new) = pair
    print("differences", {k: (old[k], new[k]) for k in old if old[k] != new[k]}, flush=True)
    assert all(old[k] == new[k] for k in ("meshes", "uv", "links"))
    assert max(abs(a - b) for a, b in zip(old["bounds"], new["bounds"])) < 1e-5
    # The Blender importer can collapse triangles with coincident corner vertices.
    assert abs(old["triangles"] - new["triangles"]) <= 1
    assert old["normals"] == new["normals"]
    diff = ImageStat.Stat(ImageChops.difference(Image.open(a), Image.open(b))).mean
    saved = pix.save_project(folder / "merged.glb")
    code = core.import_code(folder / "merged.glb")
    pix.run_blender(
        "import bpy,sys\nbpy.ops.wm.open_mainfile(filepath=sys.argv[-1])\n"
        "bpy.context.scene.objects[0].name = 'Renamed'\n"
        + code
        + "assert len(items)==1 and items[0].name=='Renamed' and len(bpy.data.objects)==1\n",
        saved,
    )
    report = dict(source=str(src), sha256=core.digest(src), default=old, merged=new, mean_pixel_delta=diff)
    core.atomic(folder / "baseline.json", report)
    print(src.name, old["components"], new["components"], "image delta", diff, flush=True)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda glb: main(sys.argv[1], glb), sys.argv[2:]))
