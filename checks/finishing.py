from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pixal3d_server as p
import studio as s
import finishing


def main(folder):
    file = folder / "ceramic.blend"
    run = p.run_blender
    run(
        """
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32)
obj=bpy.context.object
obj.scale=(1,1,1.1)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
mat=bpy.data.materials.new('Clay')
mat.use_nodes=True
mat.node_tree.nodes.get("Principled BSDF").inputs[0].default_value=(.6,.15,.03,1)
obj.data.materials.append(mat)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
""",
        file,
    )
    info = s.save_revision(run, file)
    for kind in ["retopology", "unwrap"]:
        child = finishing.edit(run, info["revision"], dict(kind=kind, texture=256, budget=1600))
        print(kind, child["details"], flush=True)
        if kind == "retopology":
            assert child["details"]["quad_faces"] > 100
        r = s.read(s.folder("revisions", child["revision"]) / "inspection.json")
        assert r["meshes"][0]["uv"]["valid"]
        images = r["meshes"][0]["materials"][0]["textures"]
        assert len(images) == 4 and all(i["packed"] for i in images)
        assert s.record(info["revision"])["sha256"] == info["sha256"]


if __name__ == "__main__":
    main(Path(sys.argv[1]))
