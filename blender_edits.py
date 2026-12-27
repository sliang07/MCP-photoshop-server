"""Operations on a new, isolated Blender revision only."""

import bpy
import bmesh
from mathutils import Vector


def apply(sc, items, operation):
    kind = operation["kind"]
    if kind in ("ground", "center"):
        from blender_finish import bounds

        points = bounds(items)
        offset = Vector((0, 0, -min(p.z for p in points)))
        if kind == "center":
            for i in (0, 1):
                offset[i] = -(min(p[i] for p in points) + max(p[i] for p in points)) / 2
        if any(o.parent or o.constraints or o.find_armature() for o in items):
            raise ValueError("Position a rig or hierarchy at its root manually")
        for o in items:
            o.location += offset
        bpy.context.view_layer.update()
        return {"translation": list(offset)}
    if kind == "normals":
        for o in items:
            o.data = o.data.copy()
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(o.data)
            bm.free()
            o.data.update()
        return {"recalculated": [o.name for o in items]}
    if kind in ("retopology", "reduce", "unwrap", "pbr"):
        from blender_finish import edit

        return edit(sc, items, operation)
    if kind == "rig":
        from blender_rig import rig

        return rig(sc, items, operation)
    raise ValueError("Unknown edit")
