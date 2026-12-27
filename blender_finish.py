"""Blender-only material, remesh and selected-to-active baking operations."""

import math
from pathlib import Path
import bpy
from mathutils import Vector


def active(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.hide_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def unique_materials(obj):
    obj.data = obj.data.copy()
    for slot in obj.material_slots:
        if slot.material:
            slot.material = slot.material.copy()
    if not obj.data.materials:
        mat = bpy.data.materials.new("Studio PBR")
        mat.use_nodes = True
        obj.data.materials.append(mat)


def enhance(items, op):
    names = []
    for obj in items:
        unique_materials(obj)
        for mat in obj.data.materials:
            if not mat or not mat.node_tree:
                continue
            tree = mat.node_tree
            for node in list(tree.nodes):
                if node.type == "NORMAL_MAP":
                    node.inputs["Strength"].default_value = op["normal_strength"]
                if node.type != "BSDF_PRINCIPLED":
                    continue
                names.append(mat.name)
                metal = node.inputs["Metallic"]
                if op["metallic"] is not None and not metal.is_linked:
                    metal.default_value = op["metallic"]
                rough = node.inputs["Roughness"]
                if rough.is_linked and op["roughness_factor"] != 1:
                    value = rough.links[0].from_socket
                    multiplier = tree.nodes.new("ShaderNodeMath")
                    multiplier.operation = "MULTIPLY"
                    multiplier.use_clamp = True
                    multiplier.inputs[1].default_value = op["roughness_factor"]
                    multiplier.location = node.location + Vector((-250, -240))
                    tree.links.new(value, multiplier.inputs[0])
                    tree.links.new(multiplier.outputs[0], rough)
                elif not rough.is_linked:
                    rough.default_value = min(1, rough.default_value * op["roughness_factor"])
    if not names:
        raise ValueError("No Principled material found")
    return dict(materials=names)


def triangles(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)


def reduce_mesh(obj, budget):
    active(obj)
    if obj.data.shape_keys or obj.find_armature():
        raise ValueError("Reduce the static source before rigging")
    if triangles(obj) > budget:
        dec = obj.modifiers.new("Triangle budget", "DECIMATE")
        dec.ratio = max(0.00001, 0.975 * budget / triangles(obj))
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)
    if not obj.data.polygons:
        raise ValueError("Empty decimation")


def project(obj):
    active(obj)
    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.data.uv_layers.new(name="Studio_UV")
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.006, correct_aspect=True)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def bake(sc, source, obj, res):
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 2
    obj.data.materials.clear()
    mat = bpy.data.materials.new("Baked PBR")
    mat.use_nodes = True
    obj.data.materials.append(mat)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    active(obj)
    source.select_set(True)
    source.hide_render = False
    obj.hide_render = False
    span = max(obj.dimensions)
    maps = {}
    for i, channel in enumerate(("Base Color", "Roughness", "Metallic", "Normal")):
        if channel != "Normal":
            for m in source.data.materials:
                if not m or not m.node_tree:
                    raise ValueError("Baking requires material nodes")
                tree = m.node_tree
                bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                out = next(
                    (n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None
                )
                if not bsdf or not out:
                    raise ValueError("Baking requires a Principled shader and material output")
                signal = bsdf.inputs[channel]
                emission = tree.nodes.new("ShaderNodeEmission")
                if signal.is_linked:
                    tree.links.new(signal.links[0].from_socket, emission.inputs[0])
                else:
                    value = signal.default_value
                    emission.inputs[0].default_value = (
                        (value, value, value, 1) if isinstance(value, float) else value
                    )
                tree.links.new(emission.outputs[0], out.inputs["Surface"])
        image = bpy.data.images.new("Studio " + channel, width=res, height=res, alpha=False)
        if channel != "Base Color":
            image.colorspace_settings.name = "Non-Color"
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.location = (-850, 350 - i * 320)
        nodes.active = tex
        tex.select = True
        result = bpy.ops.object.bake(
            type="NORMAL" if channel == "Normal" else "EMIT",
            use_selected_to_active=True,
            margin=max(4, res // 128),
            cage_extrusion=span * 0.025,
            max_ray_distance=span * 0.08,
            use_clear=True,
        )
        if "FINISHED" not in result:
            raise ValueError("Texture bake failed")
        image.pack()
        maps[channel] = tex
    for channel, tex in maps.items():
        color = tex.outputs[0]
        if channel == "Normal":
            normal = nodes.new("ShaderNodeNormalMap")
            normal.location = (-360, -400)
            links.new(color, normal.inputs["Color"])
            color = normal.outputs[0]
        links.new(color, shader.inputs[channel])
    nodes.active = maps["Base Color"]
    return list(maps)


def edit(sc, items, op):
    if op["kind"] == "pbr":
        return enhance(items, op)
    if len(items) != 1:
        raise ValueError("Prepare one static mesh per operation")
    obj = items[0]
    if obj.find_armature() or obj.data.shape_keys or obj.modifiers:
        raise ValueError("Use a prepared static mesh without modifiers, shape keys or rig")
    before = triangles(obj)
    source = obj.copy()
    source.data = obj.data.copy()
    unique_materials(source)
    sc.collection.objects.link(source)
    obj.data = obj.data.copy()
    active(obj)
    if op["kind"] == "retopology":
        result = bpy.ops.object.quadriflow_remesh(
            mode="FACES",
            target_faces=op["budget"] // 2,
            use_preserve_sharp=True,
            use_preserve_boundary=True,
            smooth_normals=True,
            seed=3,
        )
        if "FINISHED" not in result or triangles(obj) == 0:
            raise ValueError("QuadriFlow failed. Check the source for open or non-manifold geometry.")
    elif op["kind"] == "reduce":
        reduce_mesh(obj, op["budget"])
    project(obj)
    channels = bake(sc, source, obj, op["texture"])
    bpy.data.objects.remove(source, do_unlink=True)
    return dict(
        before=before,
        after=triangles(obj),
        quad_faces=sum(len(f.vertices) == 4 for f in obj.data.polygons),
        baked=channels,
        resolution=op["texture"],
        uv="Smart UV Project",
    )


def bounds(items):
    import numpy as np

    extents = []
    for obj in items:
        xyz = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        obj.data.vertices.foreach_get("co", xyz.ravel())
        mat = np.asarray(obj.matrix_world)
        xyz = xyz @ mat[:3, :3].T + mat[:3, 3]
        extents.extend([xyz.min(axis=0), xyz.max(axis=0)])
    return [Vector(np.min(extents, axis=0)), Vector(np.max(extents, axis=0))]


def export(path, target, scene, output, budget, texture, lods, collision):
    from blender_asset import select

    sc, items = select(path, scene, target)
    if any(o.find_armature() or o.data.shape_keys for o in items):
        raise ValueError("Use the pre-rig static revision with the static GLB presets")
    if abs(sc.unit_settings.scale_length - 1) > 1e-6:
        raise ValueError("Normalize scene units to meters on a working revision first")
    for obj in items:
        active(obj)
        if obj.modifiers:
            bpy.ops.object.convert(target="MESH")
        obj.data = obj.data.copy()
    before = bounds(items)
    for img in list(bpy.data.images):
        if img.source == "FILE" and max(img.size) > texture:
            ratio = texture / max(img.size)
            img.scale(*[max(1, round(d * ratio)) for d in img.size])
            img.pack()

    def save(selected, name):
        active(selected[0])
        for obj in selected:
            obj.select_set(True)
        f = Path(output, name + ".glb")
        if f.exists():
            raise FileExistsError(f)
        result = bpy.ops.export_scene.gltf(
            filepath=str(f),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_animations=False,
            export_apply=True,
            export_image_format="AUTO",
            export_materials="EXPORT",
        )
        if "FINISHED" not in result or not f.exists():
            raise ValueError("GLB export failed")
        return str(f)

    files = []
    for level in range(lods + 1):
        goal = budget // (2**level)
        total = sum(triangles(o) for o in items)
        for obj in items:
            reduce_mesh(obj, max(8, int(goal * triangles(obj) / total)))
        files.append(
            dict(
                path=save(items, "LOD" + str(level)), budget=goal, triangles=sum(triangles(o) for o in items)
            )
        )
    if collision:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(before[0] + before[1]) / 2)
        box = bpy.context.object
        box.name = "CollisionBox"
        box.dimensions = before[1] - before[0]
        files.append(dict(path=save([box], "collision"), budget=12, triangles=12))
    return dict(files=files, source_size=list(before[1] - before[0]), axis="glTF Y up", unit="meter")
