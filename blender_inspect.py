"""Read-only measurements in Blender, including evaluated meshes."""

from collections import defaultdict
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree


def materials(mesh):
    mats = []
    for mat in mesh.materials:
        if not mat or not mat.node_tree:
            mats.append({"name": mat.name if mat else None, "links": {}, "textures": []})
            continue
        images, links = [], {}
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                for name in ("Base Color", "Metallic", "Roughness", "Normal"):
                    links[name] = [l.from_node.type for l in node.inputs[name].links]
            if node.type == "TEX_IMAGE":
                im = node.image
                if not im:
                    images.append({"missing": True, "name": node.name})
                    continue
                packed = bool(im.packed_file)
                missing = (
                    not packed and im.source == "FILE" and not Path(bpy.path.abspath(im.filepath)).is_file()
                )
                images.append(
                    dict(
                        name=im.name,
                        packed=packed,
                        size=list(im.size),
                        missing=missing,
                        color_space=im.colorspace_settings.name,
                    )
                )
        mats.append(dict(name=mat.name, links=links, textures=images))
    return mats


def uv_check(mesh):
    layer = mesh.uv_layers.active
    if layer is None:
        return dict(layers=0)
    a = np.empty((len(mesh.loops), 2), dtype=np.float32)
    layer.data.foreach_get("uv", a.ravel())
    if not np.isfinite(a).all():
        return dict(layers=len(mesh.uv_layers), valid=False)
    # Coincident triangle UV centroids catch stacked islands. This is a heuristic.
    ids = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", ids.ravel())
    u = a[ids]
    v, w = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
    area = np.abs(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]) * 0.5
    centers = u[area > 1e-11].mean(axis=1).round(6)
    return dict(
        layers=len(mesh.uv_layers),
        valid=True,
        collapsed=int((area <= 1e-11).sum()),
        outside_tile=int(((a < 0) | (a > 1)).any(axis=1).sum()),
        summed_area=float(area.sum()),
        possible_stacking=len(centers) - len(np.unique(centers, axis=0)),
        coverage="UV centroids only. Mirroring may be intentional.",
    )


def geometry(mesh, world, intersections):
    mesh.calc_loop_triangles()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    try:
        seen, groups, boundary, nonmanifold, normals = set(), [], defaultdict(set), [], []
        loose, loose_edges = 0, 0
        for edge in bm.edges:
            n = len(edge.link_faces)
            if n == 1:
                a, b = (v.index for v in edge.verts)
                boundary[a].add(b)
                boundary[b].add(a)
            elif n > 2:
                nonmanifold.append(edge.index)
            elif n == 0:
                loose_edges += 1
            elif not edge.is_contiguous:
                normals.append(edge.index)
        loops, branches, visited = [], 0, set()
        for idx in boundary:
            if idx in visited:
                continue
            queue, component = [idx], []
            while queue:
                q = queue.pop()
                if q in visited:
                    continue
                visited.add(q)
                component.append(q)
                queue.extend(boundary[q] - visited)
            if all(len(boundary[q]) == 2 for q in component):
                loops.append(len(component))
            else:
                branches += 1
        for v in bm.verts:
            if v.index in seen:
                continue
            if not v.link_edges:
                loose += 1
                continue
            stack, faces = [v], 0
            while stack:
                vert = stack.pop()
                if vert.index in seen:
                    continue
                seen.add(vert.index)
                faces += sum(f.verts[0] == vert for f in vert.link_faces)
                stack.extend(
                    e.other_vert(vert) for e in vert.link_edges if e.other_vert(vert).index not in seen
                )
            groups.append((faces, v.index))
        groups.sort(reverse=True)
        degenerate = [f.index for f in bm.faces if f.calc_area() < 1e-12]
        crossings = {"coverage": "skipped"}
        if intersections:
            tree = BVHTree.FromBMesh(bm)
            bm.faces.ensure_lookup_table()
            hits = [
                (i, j)
                for i, j in tree.overlap(tree)
                if i < j and set(bm.faces[i].verts).isdisjoint(bm.faces[j].verts)
            ]
            crossings = dict(coverage="all nonadjacent faces within mesh", pairs=len(hits), examples=hits[:5])
        bm.verts.ensure_lookup_table()
        locations = [dict(faces=n, point=list(world @ bm.verts[i].co)) for n, i in groups[:8]]
        return dict(
            vertices=len(bm.verts),
            faces=len(bm.faces),
            triangles=len(mesh.loop_triangles),
            loose_vertices=loose,
            loose_edges=loose_edges,
            boundary_edges=sum(map(len, boundary.values())) // 2,
            closed_boundary_loops=len(loops),
            longest_loops=sorted(loops, reverse=True)[:8],
            branched_boundaries=branches,
            boundary_vertices=list(boundary)[:8],
            overused_edges=len(nonmanifold),
            edge_examples=nonmanifold[:8],
            inconsistent_edges=len(normals),
            degenerate_faces=len(degenerate),
            face_examples=degenerate[:8],
            intersections=crossings,
            components=len(groups),
            largest=locations,
            connectivity="vertices joined by mesh edges",
        )
    finally:
        bm.free()


def inspect_asset(
    path,
    scene="",
    target="",
    purpose="display",
    height_m=None,
    intersections=False,
    reference_dimensions=None,
):
    from blender_asset import select

    sc, items = select(path, scene, target)
    deps = bpy.context.evaluated_depsgraph_get()
    findings, reports, skipped, bounds = [], [], [], []
    if not intersections:
        skipped.append("Self-intersections")
    skipped.extend(
        ["Cross-object intersections", "Semantic identity and hidden surfaces require visual review"]
    )
    for o in items:

        def flag(reason, action, severity="review"):
            findings.append(dict(object=o.name, severity=severity, evidence=reason, action=action))

        ev = o.evaluated_get(deps)
        mesh = ev.data
        g = geometry(mesh, ev.matrix_world, intersections)
        uv, mats = uv_check(mesh), materials(mesh)
        xyz = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        if not len(xyz):
            raise ValueError(f"Empty target {o.name}")
        mat = np.asarray(ev.matrix_world)
        xyz = xyz @ mat[:3, :3].T + mat[:3, 3]
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        bounds += [lo, hi]
        original = geometry(o.data, o.matrix_world, False) if o.modifiers or o.data.shape_keys else None
        if g["components"] > 1:
            flag(
                f"{g['components']} components",
                "Compare component points with the underside and accessory views",
            )
        for key in (
            "boundary_edges",
            "overused_edges",
            "inconsistent_edges",
            "degenerate_faces",
            "loose_vertices",
            "loose_edges",
        ):
            if g[key]:
                flag(
                    f"{key} = {g[key]}", "Inspect example indices and silhouette before deciding on a repair"
                )
        if g["intersections"].get("pairs"):
            flag("Possible self-intersection", "Inspect the reported face pairs")
        if not uv.get("valid"):
            flag(
                "Missing or invalid UV",
                "Check mapping requirements",
                "error" if purpose == "game" else "review",
            )
        elif uv["possible_stacking"] or uv["collapsed"]:
            flag("UV stacking or collapsed UV faces", "Verify intentional mirrors and atlas coverage")
        if not mats:
            flag("No assigned materials", "Check target appearance")
        for m in mats:
            for tex in m["textures"]:
                if tex["missing"]:
                    flag("Missing texture " + tex["name"], "Relink on a working copy", "error")
                elif not tex["packed"]:
                    flag("External image " + tex["name"], "Pack before transfer")
        if purpose == "rigged" and (not o.find_armature() or not o.vertex_groups):
            flag("No armature or vertex groups", "Check rigid accessories separately", "error")
        if purpose == "game" and any(abs(s - 1) > 1e-4 for s in o.scale):
            flag("Unapplied scale", "Verify export transform on a copy")
        if np.ptp(xyz, axis=0)[2] < 0.015 * max(np.ptp(xyz, axis=0)):
            flag("Flat horizontal mesh", "Check for an unwanted floor")
        reports.append(
            dict(
                name=o.name,
                revision=o.get("studio_revision"),
                object_id=o.get("studio_id"),
                scale=list(o.scale),
                rotation_xyz=list(o.rotation_euler),
                bounds=[lo.tolist(), hi.tolist()],
                geometry=g,
                pre_modifier_geometry=original,
                uv=uv,
                materials=mats,
                modifiers=[m.type for m in o.modifiers],
            )
        )
    lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
    scale = sc.unit_settings.scale_length
    size = (hi - lo) * scale
    if height_m and abs(size[2] - height_m) > 0.02 * height_m:
        flag(f"Height differs from requested {height_m} m", "Check declared scene units")
    if reference_dimensions:
        ref = np.array(reference_dimensions)
        if ref.shape != (3,) or min(ref) <= 0:
            raise ValueError("Supply 3 positive reference dimensions")
        if np.max(abs(size / max(max(size), 1e-9) - ref / max(ref))) > 0.05:
            flag("Reference proportions differ", "Verify matching orientation and camera")
    if abs(lo[2]) > max(1e-5, 0.01 * (hi - lo)[2]):
        flag(f"Lowest point at {lo[2] * scale:.5g} m", "Verify intended origin and ground contact")
    total = sum(m["geometry"]["triangles"] for m in reports)
    state = "error" if any(f["severity"] == "error" for f in findings) else "review" if findings else "clear"
    unit = "mesh" if len(items) == 1 else "meshes"
    return dict(
        summary=f"{len(items)} {unit}, {total} triangles, {len(findings)} findings. {state}",
        state=state,
        triangles=total,
        purpose=purpose,
        scene=sc.name,
        units=sc.unit_settings.system,
        meters_per_unit=scale,
        bounds=[lo.tolist(), hi.tolist()],
        dimensions_m=size.tolist(),
        ground_m=float(lo[2] * scale),
        meshes=reports,
        findings=findings,
        skipped=skipped,
        excluded=[o.name for o in sc.objects if o not in items],
    )
