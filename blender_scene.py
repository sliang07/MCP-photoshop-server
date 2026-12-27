"""Local procedural sets. Props are appended from verified Blender checkpoints."""

import bpy
import math
import random
from math import pi, cos, sin
from mathutils import Vector, Matrix
from pathlib import Path
from blender_finish import bounds


def material(name, color, metal=0, rough=0.68, noise=0, wood=False, emit=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    if emit:
        bs.inputs["Emission Color"].default_value = (*color, 1)
        bs.inputs["Emission Strength"].default_value = emit
    if noise:
        nodes = tree.nodes
        tex = nodes.new("ShaderNodeTexNoise")
        tex.location = (-530, 60)
        uv = nodes.new("ShaderNodeTexCoord")
        uv.location = (-980, 100)
        vector = uv.outputs["Generated"]
        if wood:
            m = nodes.new("ShaderNodeVectorMath")
            m.location = (-770, 60)
            m.operation = "MULTIPLY"
            m.inputs[1].default_value = (1, 10, 4)
            tree.links.new(vector, m.inputs[0])
            vector = m.outputs[0]
        tree.links.new(vector, tex.inputs["Vector"])
        tex.inputs["Scale"].default_value = noise
        tex.inputs["Detail"].default_value = 4
        tex.inputs["Roughness"].default_value = 0.72
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-300, 160)
        for item, v, k in zip(ramp.color_ramp.elements, (0.28, 0.72), (0.28, 1.5)):
            item.position = v
            item.color = (*(min(1, c * k) for c in color), 1)
        tree.links.new(tex.outputs[0], ramp.inputs[0])
        tree.links.new(ramp.outputs[0], bs.inputs[0])
        bump = nodes.new("ShaderNodeBump")
        bump.location = (-270, -180)
        bump.inputs["Strength"].default_value = 0.24
        bump.inputs["Distance"].default_value = 0.018
        tree.links.new(tex.outputs[0], bump.inputs["Height"])
        tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    return mat


def assign(obj, name, mat, bevel=0):
    obj.name = name
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Soft edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.harden_normals = True
    return obj


def box(name, pos, size, mat, bevel=0.012, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos, rotation=rot)
    o = bpy.context.object
    for v in o.data.vertices:
        for i in range(3):
            v.co[i] *= size[i]
    return assign(o, name, mat, bevel)


def cyl(name, pos, r, h, mat, rot=(0, 0, 0), n=32, bev=0.005):
    bpy.ops.mesh.primitive_cylinder_add(vertices=n, radius=r, depth=h, location=pos, rotation=rot)
    return assign(bpy.context.object, name, mat, bev)


def light(name, kind, pos, color, power, radius, target=None):
    data = bpy.data.lights.new(name, kind)
    data.energy = power
    data.color = color
    if kind == "AREA":
        data.shape = "DISK"
        data.size = radius
    else:
        data.shadow_soft_size = radius
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = pos
    if target is not None:
        obj.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return obj


def workshop(g, day):
    iron = material("Blue forged steel", (0.095, 0.115, 0.132), 0.79, 0.39, 9)
    brass = material("Warm brass", (0.53, 0.23, 0.066), 0.7, 0.31, 7)
    oak = material("Quarter sawn oak", (0.155, 0.05, 0.015), 0, 0.62, 4, True)
    soot = material("Soot", (0.012, 0.009, 0.008), 0.15, 0.94, 9)
    end = material("End grain", (0.36, 0.205, 0.084), 0, 0.8, 18)
    plank = material("Ash", (0.24, 0.093, 0.029), 0, 0.61, 6, True)
    stones = [
        material("Masonry " + str(i), (0.137 * v, 0.128 * v, 0.121 * v), 0, 0.88, 6)
        for i, v in enumerate([0.52, 0.7, 0.9, 1, 1.13])
    ]
    clay = [
        material("Firebrick " + str(i), (0.23 * v, 0.098 * v, 0.053 * v), 0, 0.9, 10)
        for i, v in enumerate([0.65, 0.82, 1, 1.2])
    ]
    fire = material("Heat", (1, 0.115, 0.006), emit=11)
    coal = material("Hot core", (1, 0.34, 0.026), emit=26)
    wax = material("Beeswax", (0.72, 0.48, 0.22), 0, 0.76)
    box("Mortar floor", (0, 0, -0.15), (12, 12, 0.18), soot, 0)
    for i in range(-6, 6):
        for j in range(-4, 5):
            box(
                "Flagstone",
                (0.85 * j + 0.425 * (i % 2), 0.59 * i, -0.065),
                (0.837, 0.578, 0.13),
                g.choice(stones),
                0.019,
            )
    box("Back wall", (0, 2.83, 2), (12, 0.27, 5), stones[0])
    box("Return wall", (-3.86, -0.87, 2), (0.24, 7.6, 5), stones[0])
    for row in range(15):
        for col in range(-6, 6):
            box(
                "Stone",
                (0.754 * col + 0.377 * (row % 2), 2.61, 0.14 + 0.283 * row),
                (0.746, 0.22 + g.uniform(-0.04, 0.04), 0.274),
                g.choice(stones),
                0.018,
            )
    for x in (-3.53, -0.28, 1.98, 3.84):
        box("Post", (x, 2.28, 1.95), (3.9, 0.26, 0.26), oak, 0.019, (0, pi / 2, 0))
        for z in (0.23, 2.73, 3.1):
            box("Post band", (x, 2.28, z), (0.285, 0.29, 0.092), iron)
            cyl("Peg", (x, 2.122, z), 0.024, 0.032, brass, (pi / 2, 0, 0), 8)
    for z in (0.16, 2.95, 3.64):
        box("Beam", (0, 2.29, z), (9, 0.26, 0.25), oak, 0.02)
    for x in (-3.48, -0.25, 2.0):
        box("Knee brace", (x + 0.368, 2.27, 2.545), (1.14, 0.17, 0.14), oak, 0.015, (0, -pi / 4, 0))
    # Hearth, voussoirs and glowing coal bed
    hx = -1.85
    box("Hearth back", (hx, 2.395, 1.6), (2.15, 0.18, 2.3), soot)
    for layer in range(4):
        for k in range(5):
            box(
                "Foundation",
                (hx + (k - 2) * 0.46, 1.92, 0.104 + layer * 0.203),
                (0.448, 1.24, 0.196),
                g.choice(stones),
                0.022,
            )
    box("Hearth slab", (hx, 1.86, 0.86), (2.46, 1.43, 0.158), stones[1], 0.028)
    for side in (-1, 1):
        for i in range(5):
            box(
                "Firebrick",
                (hx + side * 0.933, 2.015, 0.981 + 0.16 * i),
                (0.36, 0.89, 0.155),
                g.choice(clay),
                0.013,
            )
    for i in range(15):
        a = (i + 0.5) * pi / 15
        box(
            "Arch stone",
            (hx + 0.887 * cos(a), 1.975, 1.692 + 0.887 * sin(a)),
            (0.333, 0.92, 0.181),
            g.choice(clay),
            0.015,
            (0, -a, 0),
        )
    box("Forge lintel", (hx, 2.2, 2.88), (2.52, 0.94, 0.21), iron, 0.028)
    box("Flue", (hx, 2.23, 3.5), (1.12, 0.81, 1.32), iron)
    for i in range(82):
        x, y = g.uniform(-0.66, 0.66), g.uniform(1.52, 2.16)
        z = 0.958 + 0.119 * (1 - abs(x) / 0.68)
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1, radius=g.uniform(0.061, 0.135), location=(hx + x, y, z)
        )
        o = assign(bpy.context.object, "Ember", g.choice([fire, coal, soot, soot, soot, iron]))
        o.scale.z = g.uniform(0.51, 0.86)
    for i in range(32):
        x = g.uniform(-0.57, 0.57)
        cyl(
            "Spark",
            (hx + x, 1.81 + g.uniform(-0.17, 0.1), 1.1 + g.random() ** 2 * 0.78),
            g.uniform(0.001, 0.005),
            g.uniform(0.009, 0.034),
            coal,
            (0, g.uniform(-0.4, 0.4), 0),
            5,
            0,
        )
    box("Heated billet", (hx + 0.07, 1.24, 1.031), (0.065, 1.46, 0.059), iron, 0.006, (0, 0, -0.48))
    box("Hot tip", (hx - 0.315, 1.941, 1.031), (0.066, 0.25, 0.059), fire, 0.006, (0, 0, -0.48))
    light("Forge", "POINT", (hx, 1.46, 1.31), (1, 0.19, 0.036), 330, 0.45)
    # Hot flame silhouettes with drifting tips, tapering from each bed of coals.
    for i in range(16):
        x, y = hx + g.uniform(-0.57, 0.57), g.uniform(1.75, 2.04)
        h = g.uniform(0.15, 0.62) * (0.95 - abs(x - hx) * 0.7)
        dx = g.uniform(-0.13, 0.1)
        verts, quads = [], []
        count = 9
        for ring in range(9):
            t = ring / 8
            r = 0.07 * (1 - t) ** 0.72 + 0.0005
            for k in range(count):
                a = 2 * pi * k / count
                verts.append(
                    (
                        x + dx * t + 0.035 * math.sin(t * 6) + r * math.cos(a),
                        y + 0.58 * r * math.sin(a),
                        1.038 + h * t,
                    )
                )
                if ring > 0:
                    j = ring * count
                    m = (k + 1) % count
                    quads.append((j + k - count, j + m - count, j + m, j + k))
        mesh = bpy.data.meshes.new("Flame")
        mesh.from_pydata(verts, [], quads)
        mesh.materials.append(fire)
        mesh.materials.append(coal)
        for face in mesh.polygons:
            face.material_index = int(face.index < 18)
            face.use_smooth = True
        flame = bpy.data.objects.new("Flame", mesh)
        bpy.context.scene.collection.objects.link(flame)
    # Coopered water barrel and central stump with wrought iron bands
    for x, y, r, h, barrel in [(-1.42, -0.38, 0.39, 0.91, True), (0, -0.34, 0.50, 0.79, False)]:
        bodyheight = h - 0.085 if barrel else h - 0.013
        cyl("Wood core", (x, y, bodyheight / 2), r * 0.965, bodyheight, oak, n=24)
        for i in range(24):
            a = i * 2 * pi / 24
            box(
                "Stave",
                (x + r * 0.97 * cos(a), y + r * 0.97 * sin(a), h / 2),
                (h, r * 0.24, 0.058),
                g.choice([oak, oak, plank]),
                0.009,
                (0, pi / 2, a),
            )
        for z in (0.115, h - 0.12):
            cyl("Hoop", (x, y, z), r + 0.032, 0.083, iron, n=32)
            for i in range(15):
                a = i * 2 * pi / 15
                cyl(
                    "Rivet",
                    (x + (r + 0.036) * cos(a), y + (r + 0.036) * sin(a), z),
                    0.018,
                    0.017,
                    brass,
                    (0, pi / 2, a),
                    8,
                    0.002,
                )
        top = material("Quench water", (0.022, 0.082, 0.093), 0.47, 0.12) if barrel else end
        cyl("Top", (x, y, h - (0.081 if barrel else 0.012)), r * 0.921, 0.024, top)
        if barrel:
            bpy.ops.mesh.primitive_torus_add(
                major_radius=r * 0.94,
                minor_radius=0.033,
                major_segments=32,
                minor_segments=8,
                location=(x, y, h),
            )
            assign(bpy.context.object, "Water barrel lip", oak)
    # Bench, tool rails and waiting brass stock
    for x in (0.38, 2.41):
        for y in (0.79, 1.46):
            box("Trestle", (x, y, 0.45), (0.9, 0.127, 0.14), oak, 0.01, (0, pi / 2, 0))
    for j in range(4):
        box("Bench plank", (1.39, 0.733 + j * 0.26, 0.925), (2.49, 0.252, 0.11), plank)
    for z in (1.68, 2.23):
        box("Tool rack", (1.02, 2.22, z), (2.05, 0.17, 0.104), oak)
    for i in range(7):
        x = 0.04 + 0.16 * i
        bottom = 1.21 + (i % 3) * 0.072
        cyl("Tool handle", (x, 2.063, bottom + 0.25), 0.033, 0.5, plank)
        cyl("Tool shaft", (x, 2.063, 1.956), 0.022, 0.525, iron)
        box("Chisel", (x, 2.063, 2.214), (0.083, 0.047, 0.105), iron, 0.006)
        cyl("Ferrule", (x, 2.063, bottom + 0.47), 0.038, 0.067, brass)
    for i in range(5):
        box(
            "Ingot",
            (2.20, 0.924 + 0.123 * (i % 3), 1.017 + (i // 3) * 0.073),
            (0.386, 0.113, 0.073),
            brass,
            0.015,
        )
    for x, z in [(1.71, 0.21), (1.83, 0.32), (1.94, 0.15)]:
        cyl("Candle", (x, 1.45, 0.98 + z * 0.5), 0.042, z, wax)
        cyl("Wick", (x, 1.45, 1 + z), 0.005, 0.04, soot, n=8)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=12, ring_count=8, radius=0.014, location=(x, 1.45, 1.037 + z)
        )
        assign(bpy.context.object, "Candle flame", coal).scale.z = 2.2
    light("Candle", "POINT", (1.81, 1.38, 1.34), (1, 0.39, 0.09), 34, 0.14)
    # Stacked split oak and iron flat stock under the workbench
    for row in range(4):
        for j in range(5 - row % 2):
            x = 1.31 + j * 0.206 + (row % 2) * 0.103
            y = 1.19 + g.uniform(-0.055, 0.055)
            z = 0.106 + row * 0.18
            cyl("Split oak", (x, y, z), 0.103, 0.84, oak, (pi / 2, 0, 0), 9)
            cyl("Growth ring", (x, y - 0.42, z), 0.092, 0.014, end, (pi / 2, 0, 0), 9)
    for j in range(5):
        box(
            "Steel bar",
            (0.84, 0.98, 0.026 + 0.051 * j),
            (0.43, 0.34, 0.05),
            iron,
            0.005,
            (0, 0, -0.08 + 0.05 * j),
        )
    for i in range(20):
        x = g.uniform(-2.92, -1.06)
        y = g.uniform(0.33, 1.16)
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1, radius=g.uniform(0.012, 0.044), location=(x, y, 0.02)
        )
        assign(bpy.context.object, "Cinder", soot)
    # Blue clerestory and black hanging links
    glass = material("Skylight", (0.27, 0.64, 1), emit=4 if day else 1.8)
    for x in (-3.67,):
        box("Window", (x, 0.12, 2.13), (0.09, 2.55, 2.47), glass)
        for i in range(6):
            box("Mullion", (x + 0.062, -1.155 + 0.51 * i, 2.13), (0.13, 0.067, 2.52), oak)
        for z in (0.9, 1.72, 2.54, 3.36):
            box("Transom", (x + 0.07, 0.12, z), (0.13, 2.61, 0.092), oak)
    for x, y, count in [(-2.93, 0.67, 15), (-2.68, 0.68, 9), (2.48, 1.6, 18)]:
        for i in range(count):
            bpy.ops.mesh.primitive_torus_add(
                major_radius=0.049,
                minor_radius=0.011,
                major_segments=16,
                minor_segments=6,
                location=(x, y, 3.48 - i * 0.109),
                rotation=(pi / 2, 0, pi * (i % 2) / 2),
            )
            link = assign(bpy.context.object, "Link", iron)
            link.scale.y = 1.52
    light("Window", "AREA", (-3.36, -0.37, 2.84), (0.25, 0.56, 1), 600 if day else 360, 2.38, (0, 0, 1))
    light("Warm rim", "AREA", (0.14, 1.57, 2.74), (1, 0.48, 0.18), 225, 1.91, (0, -0.3, 1.25))
    light("Front fill", "AREA", (2, -2.6, 3.8), (0.71, 0.84, 1), 160, 3.9, (0, 0, 1))
    light("Sun across bench", "AREA", (-1, -3, 4.1), (1, 0.78, 0.52), 140, 2.15, (0, 0, 0.78))


def place(sc, spec):
    with bpy.data.libraries.load(spec["path"], link=False) as (available, load):
        if not all(n in available.objects for n in spec["names"]):
            raise ValueError("A named mesh is unavailable in this revision")
        load.objects = spec["names"]
    items = list(load.objects)
    group = bpy.data.collections.new(spec["title"])
    sc.collection.children.link(group)
    for obj in items:
        if obj.parent or obj.find_armature() or obj.type != "MESH":
            raise ValueError("Scene placement currently accepts unparented static props")
        group.objects.link(obj)
        obj["source_revision"] = spec["revision"]
        if spec.get("demo_finish") and obj.data.materials:
            old = obj.data.materials[0].name.split(".")[0]
            recipe = {
                "Ash": ((0.19, 0.065, 0.019), 0.02, 0.59),
                "Copper face": ((0.6, 0.21, 0.055), 0.76, 0.36),
                "Mark": ((0.72, 0.36, 0.05), 0.65, 0.38),
                "Grip": ((0.075, 0.025, 0.015), 0.06, 0.78),
            }
            c, m, r = recipe.get(old, ((0.115, 0.152, 0.18), 0.73, 0.34))
            obj.data.materials[0] = material("Workshop " + old, c, m, r, 9, old == "Ash")
    bpy.context.view_layer.update()
    from mathutils import Euler

    turn = Euler([math.radians(d) for d in spec["rotation"]]).to_matrix().to_4x4()
    for obj in items:
        obj.matrix_world = turn @ obj.matrix_world
    bpy.context.view_layer.update()

    def limits():
        dg = bpy.context.evaluated_depsgraph_get()
        return bounds([o.evaluated_get(dg) for o in items])

    a, b = limits()
    scale = spec["width"] / max(b - a)
    delta = Vector(spec["base"]) - Vector(((a.x + b.x) * 0.5, (a.y + b.y) * 0.5, a.z)) * scale
    for obj in items:
        obj.matrix_world = Matrix.Translation(delta) @ Matrix.Scale(scale, 4) @ obj.matrix_world
    bpy.context.view_layer.update()
    a, b = limits()
    supports = []
    if spec.get("rack_mount"):
        # Fit two forward-facing pegs to the underside at different cross sections.
        dg = bpy.context.evaluated_depsgraph_get()
        points = []
        for obj in items:
            mesh = obj.evaluated_get(dg)
            points.extend(mesh.matrix_world @ v.co for v in mesh.data.vertices)
        bronze = material("Rack pegs", (0.46, 0.21, 0.043), 0.83, 0.29)
        for fraction in (0.29, 0.84):
            radius = 0.023
            x = a.x + (b.x - a.x) * fraction
            candidates = [
                (v.z - math.sqrt(max(0, radius**2 - (v.x - x) ** 2)), v.y)
                for v in points
                if abs(v.x - x) < radius
            ]
            if not candidates:
                continue
            z, y = min(candidates)
            y0 = min(y - 0.115, a.y - 0.026)
            cyl("Keeper", (x, (y0 + 2.19) / 2, z), radius, 2.19 - y0, bronze, (pi / 2, 0, 0))
            cyl("Cap", (x, y0, z), 0.034, 0.019, bronze, (pi / 2, 0, 0), 16, 0.004)
            box("Back plate", (x, 2.145, (z + 1.68) / 2), (0.06, 0.05, abs(z - 1.68) + 0.076), bronze, 0.005)
            supports.append([x, y, z])
    return dict(
        revision=spec["revision"],
        title=spec["title"],
        bounds=[list(a), list(b)],
        rack_pegs=supports,
        contact_error=round(abs(a.z - spec["base"][2]), 6),
        support=spec["support"],
    )


def assemble(output, specs, brief, environment, day, pixels, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.name = "The Ember Room" if environment == "workshop" else "Asset stage"
    sc["brief"] = brief
    sc.world = bpy.data.worlds.new("Night sky")
    sc.world.use_nodes = True
    node = sc.world.node_tree.nodes.get("Background")
    node.inputs[0].default_value = (0.09, 0.13, 0.21, 1)
    node.inputs[1].default_value = 0.36
    if environment == "workshop":
        workshop(random.Random(307), day)
    else:
        from blender_views import studio_lights

        box("Stage", (0, 0, -0.07), (18, 18, 0.14), material("Oyster", (0.28, 0.29, 0.31)), 0.02)
        studio_lights(sc, Vector((0, 0, 0.4)), 3)
    placed = [place(sc, i) for i in specs]
    collisions = []
    for i, a in enumerate(placed):
        for b in placed[i + 1 :]:
            if all(
                min(a["bounds"][1][k], b["bounds"][1][k]) - max(a["bounds"][0][k], b["bounds"][0][k]) > 0.002
                for k in range(3)
            ):
                collisions.append((a["title"], b["title"]))
    camera = bpy.data.cameras.new("Workshop camera")
    cam = bpy.data.objects.new("Workshop camera", camera)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = (2.11, -5.58, 2.78) if environment == "workshop" else (1, -max(4, len(specs) * 1.75), 2.0)
    target = Vector((-0.10, 0.32, 1.16) if environment == "workshop" else (0, 0, 0.5))
    if environment == "stage":
        low = Vector([min(obj["bounds"][0][k] for obj in placed) for k in range(3)])
        high = Vector([max(obj["bounds"][1][k] for obj in placed) for k in range(3)])
        target = (low + high) * 0.5
        cam.location = target + Vector((0.15, -1, 0.26)) * max(2, (high - low).length * 2.15)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    camera.lens = 41.5
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.device = "CPU"
    sc.cycles.max_bounces = 5
    sc.cycles.sample_clamp_indirect = 6
    sc.render.resolution_percentage = 100
    sc.render.resolution_x = pixels
    sc.render.resolution_y = round(pixels * 0.625)
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = "//workshop.png"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -0.82
    bpy.ops.file.pack_all()
    dest = Path(output) / "workshop.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(dest), load_ui=False, use_scripts=False)
    if not bpy.context.scene.camera:
        raise ValueError("Packed scene failed to reopen")
    missing = [i.name for i in bpy.data.images if i.source == "FILE" and not i.packed_file]
    if missing:
        raise ValueError("Unpacked textures: " + str(missing))
    bpy.ops.render.render(write_still=True)
    return dict(
        file=str(dest),
        preview=str(dest.with_suffix(".png")),
        placements=placed,
        collision_candidates=collisions,
        coverage="world mesh bounds across placed props",
        objects=len(bpy.context.scene.objects),
        packed=True,
    )
