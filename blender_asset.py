"""Runs only inside a clean background Blender process."""

import json
from pathlib import Path
import bpy
import asset_core as core


def select(path, scene="", target="", asset="", revision=""):
    if path.lower().endswith(".glb"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        identity = core.digest(path)
        core.import_glb(path, asset or identity, revision or identity)
    else:
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    if scene:
        if scene not in bpy.data.scenes:
            raise ValueError("Select a scene: " + str(list(bpy.data.scenes.keys())))
        bpy.context.window.scene = bpy.data.scenes[scene]
    elif len(bpy.data.scenes) > 1:
        raise ValueError("Multiple scenes. Choose one: " + str(list(bpy.data.scenes.keys())))
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    objects = [o for o in sc.objects if o.type == "MESH"]
    if target and target != "*":
        selected = [o for o in objects if target in (o.name, o.get("studio_id"), o.get("studio_revision"))]
        if len(selected) > 1 and any(o.get("studio_revision") != target for o in selected):
            raise ValueError("Ambiguous object ID " + target)
    elif target == "*" or path.lower().endswith(".glb") or len(objects) == 1:
        selected = objects
    else:
        selected = []
    if not selected:
        raise ValueError("Choose an object or * for all meshes: " + str([o.name for o in objects])[:400])
    return sc, selected


def checkpoint(path, scene, target, asset, revision, output, operation):
    sc, items = select(path, scene, target, asset, revision)
    details = {}
    if operation:
        from blender_edits import apply

        details = apply(sc, items, operation)
    groups = set()
    for i, o in enumerate(items):
        o["studio_asset"], o["studio_revision"] = asset, revision
        o["studio_id"] = revision + "-" + str(i)
        groups.update(c for c in o.users_collection if c.get("studio_revision"))
    for c in groups:
        if set(c.all_objects).issubset(items):
            c["studio_asset"], c["studio_revision"] = asset, revision
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    names = sorted(o.name for o in items)
    scene_name = sc.name
    if Path(output).exists():
        raise FileExistsError(output)
    bpy.ops.wm.save_as_mainfile(filepath=output, compress=True, check_existing=False)
    sc, items = select(output, scene_name, revision)
    if sorted(o.name for o in items) != names or not all(o.data.polygons for o in items):
        raise ValueError("Checkpoint verification failed")
    return dict(
        objects=names,
        scene=scene_name,
        target=revision,
        details=details,
        unpacked=[i.name for i in bpy.data.images if i.source == "FILE" and not i.packed_file],
    )


def dispatch(filename):
    path = Path(filename)
    req = json.loads(path.read_text("utf-8"))
    from blender_inspect import inspect_asset
    from blender_views import views

    from blender_finish import export

    from blender_scene import assemble

    handlers = {
        "assemble": assemble,
        "export": export,
        "checkpoint": checkpoint,
        "inspect": inspect_asset,
        "views": views,
    }
    result = handlers[req["action"]](**req["params"])
    core.atomic(path.with_name("response.json"), result)
