"""File boundaries, fingerprints and Blender import shared by live and offline tools."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile


def local(path, extensions=(".glb", ".blend")):
    p = Path(path).expanduser()
    if not p.is_absolute() or str(p).startswith("\\\\"):
        raise ValueError("Expected an absolute local file path")
    p = p.resolve(strict=True)
    if str(p).startswith("\\\\") or not p.is_file() or p.suffix.lower() not in extensions:
        raise ValueError(f"Select a local {extensions} file")
    return p


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def import_glb(path, asset, revision):
    """Also emitted as ordinary bpy code for execute_blender_code in safe mode."""
    import bpy

    scene = bpy.context.scene
    groups = [c for c in bpy.data.collections if c.get("studio_revision") == revision]
    tagged = [o for o in bpy.data.objects if o.get("studio_revision") == revision]
    if groups or tagged:
        if (
            len(groups) != 1
            or groups[0] not in list(scene.collection.children_recursive)
            or groups[0].get("studio_asset") != asset
            or len(tagged) != groups[0].get("studio_count")
            or set(tagged) != set(groups[0].all_objects)
            or len(set(o.get("studio_id") for o in tagged)) != len(tagged)
        ):
            raise ValueError("Ambiguous or incomplete revision: " + str([o.name for o in tagged]))
        return tagged
    if bpy.context.mode != "OBJECT":
        raise ValueError("Switch to Object mode before importing")
    prior = set(bpy.data.objects)
    old_active = bpy.context.view_layer.objects.active
    selected = list(bpy.context.selected_objects)
    try:
        result = bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True, import_pack_images=True)
        new = [o for o in bpy.data.objects if o not in prior]
        if "FINISHED" not in result or not any(o.type == "MESH" for o in new):
            raise ValueError("No mesh was imported")
        group = bpy.data.collections.new("Asset " + revision[:12])
        scene.collection.children.link(group)
        group["studio_asset"], group["studio_revision"], group["studio_count"] = asset, revision, len(new)
        for i, obj in enumerate(new):
            group.objects.link(obj)
            for parent in list(obj.users_collection):
                if parent != group:
                    parent.objects.unlink(obj)
            obj["studio_asset"], obj["studio_revision"] = asset, revision
            obj["studio_id"] = revision + "-" + str(i)
        return new
    finally:
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = old_active


def import_code(path, revision=None, asset=None):
    p = local(path, (".glb",))
    revision = revision or digest(p)
    return (
        inspect.getsource(import_glb)
        + f"\nitems = import_glb({str(p)!r}, {asset or revision!r}, {revision!r})\n"
        "print([(obj.name, obj.get('studio_id')) for obj in items])\n"
    )


def blender(run, action, **params):
    """Transport arguments and large structured results without quoting user code."""
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder, "request.json")
        atomic(job, dict(action=action, params=params))
        run(
            "import sys; sys.path.insert(0,sys.argv[-2]); import blender_asset; "
            "blender_asset.dispatch(sys.argv[-1])",
            Path(__file__).resolve().parent,
            job,
        )
        return json.loads(job.with_name("response.json").read_text("utf-8"))
