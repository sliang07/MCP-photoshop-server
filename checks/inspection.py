"""Exercise real Blender without modifying the source files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import studio as s
import pixal3d_server as pix
import asset_core as core

fixture = """
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
o=bpy.context.object
o.name='Buckle'
m=bpy.data.materials.new('Broken link')
m.use_nodes=True
n=m.node_tree.nodes.new('ShaderNodeTexImage')
n.image=bpy.data.images.new('Missing',32,32)
n.image.source='FILE'
n.image.filepath='//nonexistent-texture.png'
o.data.materials.append(m)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=3,y_subdivisions=3,location=(0,0,-2))
o=bpy.context.object
o.name='Open rim'
o.modifiers.new('Subdivide','SUBSURF')
me=bpy.data.meshes.new('Triple edge')
me.from_pydata([(0,0,0),(0,0,1),(1,1,0),(-1,1,0),(1,-1,0),(5,5,5)],[],[(0,1,2),(1,0,3),(0,1,4)])
bpy.context.scene.collection.objects.link(bpy.data.objects.new('Triple',me))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
if __name__ == "__main__":
    out = Path(sys.argv[1])
    file = out / "fixture.blend"
    run = pix.run_blender
    run(fixture, file)
    before = core.digest(file)
    report = s.measure(run, s.source(file, target="*"), intersections=True)
    assert any("Missing texture" in f["evidence"] for f in report["findings"])
    byname = {o["name"]: o for o in report["meshes"]}
    assert byname["Open rim"]["geometry"]["closed_boundary_loops"] == 1
    assert byname["Open rim"]["pre_modifier_geometry"]
    assert byname["Triple"]["geometry"]["overused_edges"] == 1
    assert byname["Triple"]["geometry"]["loose_vertices"] == 1
    assert core.digest(file) == before
    print(report["summary"], flush=True)
    for target in ["Shieldmaiden_Pixal3D", "Shieldmaiden_v2"]:
        r = s.measure(run, s.source(sys.argv[2], target=target))
        assert len(r["meshes"]) == 1 and r["meshes"][0]["name"] == target
        core.atomic(out / (target + ".json"), r)
        print(target, r["summary"], flush=True)
    for arg in sys.argv[3:]:
        r = s.measure(run, s.source(arg))
        core.atomic(out / (Path(arg).stem + ".json"), r)
        print(Path(arg).name, r["summary"], r["meshes"][0]["geometry"]["components"], flush=True)
