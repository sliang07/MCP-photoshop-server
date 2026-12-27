"""Local upright humanoid rig, intentionally a starting point for artist weight review."""

import math
import bpy
import numpy as np
from mathutils import Vector
from blender_finish import active, bounds


def rig(sc, items, op):
    if len(items) != 1:
        raise ValueError("Select one prepared humanoid mesh")
    obj = items[0]
    if obj.parent or obj.modifiers or obj.vertex_groups or obj.data.shape_keys:
        raise ValueError("Use a separate static character without a parent, modifiers, shape keys or weights")
    low, high = bounds(items)
    height = (high - low).z
    width = (high - low).x
    if height <= 0 or not 0.32 < width / height < 1.25 or (high - low).y > height * 0.58:
        raise ValueError("Expected upright biped, Z up, front facing -Y")
    mid = (low + high) / 2
    origin = Vector((mid.x, mid.y, low.z))
    span = width * 0.46 / height
    t = op["pose"] == "T"
    specs = []

    def bone(name, parent, a, b):
        specs.append((name, parent, origin + height * Vector(a), origin + height * Vector(b)))

    bone("Hips", None, (0, 0, 0.46), (0, 0, 0.56))
    bone("Spine", "Hips", (0, 0, 0.56), (0, 0, 0.69))
    bone("Chest", "Spine", (0, 0, 0.69), (0, 0, 0.805))
    bone("Neck", "Chest", (0, 0, 0.805), (0, 0, 0.865))
    bone("Head", "Neck", (0, 0, 0.865), (0, 0, 0.986))
    for side, sign in [("L", 1), ("R", -1)]:
        shoulder = (sign * 0.108, 0, 0.79)
        elbow = (sign * (span * 0.68), 0, 0.79 if t else 0.635)
        wrist = (sign * span * 0.935, -0.01, 0.79 if t else 0.50)
        end = (sign * span, -0.016, 0.79 if t else 0.434)
        hip = (sign * 0.061, 0, 0.485)
        knee = (sign * 0.091, -0.012, 0.262)
        ankle = (sign * 0.118, 0.001, 0.065)
        bone("Clavicle." + side, "Chest", (0, 0, 0.795), shoulder)
        bone("Arm." + side, "Clavicle." + side, shoulder, elbow)
        bone("Forearm." + side, "Arm." + side, elbow, wrist)
        bone("Hand." + side, "Forearm." + side, wrist, end)
        bone("Thigh." + side, "Hips", hip, knee)
        bone("Shin." + side, "Thigh." + side, knee, ankle)
        bone("Foot." + side, "Shin." + side, ankle, (sign * 0.118, -0.092, 0.035))
    arm = bpy.data.armatures.new("Studio skeleton")
    skeleton = bpy.data.objects.new("Biped", arm)
    sc.collection.objects.link(skeleton)
    skeleton.show_in_front = True
    arm.display_type = "STICK"
    active(skeleton)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, a, b in specs:
        part = arm.edit_bones.new(name)
        part.head = a
        part.tail = b
        part.align_roll(Vector((0, -1, 0)))
        if parent:
            part.parent = arm.edit_bones[parent]
            part.use_connect = (a - part.parent.tail).length < 1e-6
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data = obj.data.copy()

    def coords(mesh):
        xyz = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        mat = np.array(obj.matrix_world)
        return xyz @ mat[:3, :3].T + mat[:3, 3]

    xyz = coords(obj.data)
    distances = []
    for name, _, a, b in specs:
        vec = np.asarray(b - a)
        delta = xyz - np.asarray(a)
        along = np.clip((delta @ vec) / (vec @ vec), 0, 1)
        distances.append(np.linalg.norm(delta - along[:, None] * vec, axis=1) / height)
    dist = np.stack(distances, axis=1)
    near = np.argpartition(dist, 2, axis=1)[:, :3]
    weight = np.exp(-np.take_along_axis(dist, near, axis=1) / 0.019)
    weight /= weight.sum(axis=1, keepdims=True)
    # Quantize once so Blender can apply groups in batches, always summing to one.
    weight = np.floor(weight * 255).astype(int)
    weight[:, 0] += 255 - weight.sum(axis=1)
    for i, (name, _, _, _) in enumerate(specs):
        group = obj.vertex_groups.new(name=name)
        ids, columns = np.where(near == i)
        w = weight[ids, columns]
        for value in np.unique(w):
            if value:
                group.add(ids[w == value].tolist(), float(value) / 255, "REPLACE")
    modifier = obj.modifiers.new("Deform", "ARMATURE")
    modifier.object = skeleton
    modifier.use_deform_preserve_volume = True
    sc.frame_start, sc.frame_end = 1, 32
    for frame, factor in ((1, 0), (16, 1), (32, 0)):
        for name, angle in (("Forearm.L", 22), ("Forearm.R", 12), ("Head", -4)):
            joint = skeleton.pose.bones[name]
            joint.rotation_mode = "XYZ"
            joint.rotation_euler.x = math.radians(angle) * factor
            joint.keyframe_insert(data_path="rotation_euler", frame=frame)
    skeleton.animation_data.action.name = "Local deformation check"

    def sample(frame):
        sc.frame_set(frame)
        return coords(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)

    rest = sample(1)
    pose = sample(16)
    end = sample(32)
    sc.frame_set(1)
    displacement = np.linalg.norm(pose - rest, axis=1)
    errors = [abs(sum(g.weight for g in v.groups) - 1) > 1e-5 for v in obj.data.vertices]
    if (
        any(errors)
        or displacement.max() < height * 0.005
        or not np.isfinite(pose).all()
        or not np.allclose(rest, end, atol=1e-5)
    ):
        raise ValueError("Weight or pose verification failed")
    return dict(
        bones=len(specs),
        vertices=len(xyz),
        unweighted=sum(errors),
        moving_vertices=int((displacement > height * 0.003).sum()),
        motion_relative_to_height=round(float(displacement.max() / height), 4),
        pose_frames=[1, 16, 32],
        note="Starting rig. Check shoulder, garment, hair and accessory weights.",
    )
