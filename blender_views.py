"""Repeatable cameras. This process never saves over a scene."""

import math
from pathlib import Path
import bpy
from mathutils import Vector

from blender_asset import select

AXES = {
    "front": (0, -1, 0),
    "right": (1, 0, 0),
    "back": (0, 1, 0),
    "left": (-1, 0, 0),
    "top": (0, 0, 1),
    "underside": (0, 0, -1),
    "beauty": (0.8, -1, 0.55),
}


def studio_lights(scene, center, size):
    world = scene.world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.7, 0.73, 0.8, 1)
    bg.inputs[1].default_value = 0.35
    for pos, power in [((-2, -2, 3), 150), ((2, -1, 1), 55), ((1, 2, 2), 95)]:
        lamp = bpy.data.lights.new("Softbox", "AREA")
        lamp.energy, lamp.size = power * size**2, size * 2
        obj = bpy.data.objects.new("Softbox", lamp)
        scene.collection.objects.link(obj)
        obj.location = center + Vector(pos) * size
        obj.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()


def views(
    path,
    target,
    scene,
    output,
    frame=None,
    style="texture",
    pixels=512,
    steps=0,
    beauty=True,
    rig=False,
    fov=20.0,
    pose_frame=None,
):
    sc, items = select(path, scene, target)
    if pose_frame is not None:
        sc.frame_set(pose_frame)
    deps = bpy.context.evaluated_depsgraph_get()
    from blender_finish import bounds

    low, high = bounds([o.evaluated_get(deps) for o in items])
    corners = [low, high]
    if not frame:
        frame = {
            "center": list((low + high) * 0.5),
            "scale": max(high - low) * 1.12,
            "orbit_scale": (high - low).length * 1.06,
        }
    center = Vector(frame["center"])
    size = frame["scale"]
    if rig:
        # Include perspective depth so the nearest end does not clip in side views.
        size = max(max(high - low) * 1.1 + math.tan(math.radians(fov / 2)) * max((high - low).xy), size)
        frame["scale"] = size
    if size <= 1e-7:
        raise ValueError("Empty bounds")
    # A new scene avoids hidden collections, original lights, camera markers and compositor settings.
    temp = bpy.data.scenes.new("Review")
    for obj in items:
        ev = obj.evaluated_get(deps)
        copy = bpy.data.objects.new(obj.name, bpy.data.meshes.new_from_object(ev, depsgraph=deps))
        copy.matrix_world = obj.matrix_world
        temp.collection.objects.link(copy)
        for source_slot, slot in zip(obj.material_slots, copy.material_slots):
            slot.material = source_slot.material
            if slot.material and slot.material.node_tree:
                nodes = slot.material.node_tree.nodes
                for n in nodes:
                    if n.type == "BSDF_PRINCIPLED" and n.inputs["Base Color"].is_linked:
                        tex = n.inputs["Base Color"].links[0].from_node
                        if tex.type == "TEX_IMAGE":
                            nodes.active = tex
    sc = bpy.context.window.scene = temp
    data = bpy.data.cameras.new("Fixed")
    data.type = "PERSP" if rig else "ORTHO"
    data.angle = math.radians(fov)
    data.clip_start, data.clip_end = max(size / 10000, 0.00001), max(size * 30, 100)
    camera = sc.camera = bpy.data.objects.new("Fixed", data)
    sc.collection.objects.link(camera)
    sc.render.resolution_x = sc.render.resolution_y = pixels
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    if style == "pbr":
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 5
        sc.cycles.use_denoising = True
        sc.cycles.device = "CPU"
        studio_lights(sc, center, size)
    else:
        sc.render.engine = "BLENDER_WORKBENCH"
        shading = sc.display.shading
        shading.light = "STUDIO"
        shading.color_type = "TEXTURE" if style == "texture" else "SINGLE"
        shading.single_color = (0.65, 0.67, 0.69)
        shading.show_cavity = style == "solid"
        sc.display.render_aa = "8"
    cameras = {}

    def shoot(name, direction, orbit=False):
        side = Vector(direction).normalized()
        data.ortho_scale = frame["orbit_scale"] if orbit else size
        distance = size * 0.5 / math.tan(data.angle * 0.5) if rig else size * 4
        camera.location = center + side * distance
        camera.rotation_euler = (-side).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(Path(output, name + ".png"))
        bpy.ops.render.render(write_still=True)
        cameras[name] = dict(
            location=list(camera.location), rotation=list(camera.rotation_euler), scale=data.ortho_scale
        )

    for name, axis in AXES.items():
        if rig and name not in ("front", "back", "left", "right"):
            continue
        if beauty or name != "beauty":
            shoot(name, axis, name == "beauty")
    for i in range(steps):
        angle = 2 * math.pi * i / steps
        shoot(f"turn{i:03}", (math.sin(angle), -math.cos(angle), 0.18), True)
    return dict(
        frame=frame,
        cameras=cameras,
        style=style,
        pixels=pixels,
        objects=[o.name for o in items],
        bounds=[list(low), list(high)],
        possible_crop=max(abs(v[i] - center[i]) for v in corners for i in range(3)) > 0.5 * size,
    )
