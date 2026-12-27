"""Fixed-source draft comparisons, optional live GPU execution."""

import asyncio, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pixal3d_server as p
import asset_core as core
import gpu_handoff as gpu
import sources


def fixture(output):
    output.mkdir(exist_ok=True, parents=True)
    f = output / "hammer.blend"
    if not f.exists():
        p.run_blender(
            """
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
def block(name,location,scale,color):
    bpy.ops.mesh.primitive_cube_add(size=2,location=location)
    o=bpy.context.object
    o.name=name
    o.scale=scale
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    b=o.modifiers.new("Bevel","BEVEL")
    b.width=.025
    b.segments=4
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*color,1)
    m.use_nodes=True
    m.node_tree.nodes.get("Principled BSDF").inputs[0].default_value=m.diffuse_color
    o.data.materials.append(m)
block("Ash",(0,0,.45),(.074,.06,.45),(.34,.132,.065))
block("Grip",(0,0,.22),(.083,.07,.19),(.1,.043,.019))
block("Head",(0,0,.89),(.32,.12,.115),(.2,.24,.31))
block("Copper face",(-.345,0,.89),(.045,.135,.14),(.96,.23,.04))
block("Peen",(.365,0,.89),(.08,.06,.065),(.32,.42,.48))
block("Mark",(0,-.12,.89),(.058,.02,.058),(.86,.5,.1))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
""",
            f,
        )
    core.blender(
        p.run_blender, "views", path=str(f), scene="", target="*", output=str(output), rig=True, pixels=512
    )
    images = {k: str(output / (k + ".png")) for k in ["front", "right", "left", "back"]}
    front = images.pop("front")
    graph, views = sources.multi(p.GRAPH.with_name("pixal3d_multiview.json"), front, images, 20, True)
    assert graph["298"]["inputs"]["left"] == [views["right"][0], 0]
    assert graph["298"]["inputs"]["right"] == [views["left"][0], 0]
    return front, images


async def experiment(output, axe, character):
    front, views = fixture(output)
    if "--execute" not in sys.argv:
        return
    jobs = [
        ("front", front, {}),
        ("pair_calibrated", front, dict(extra_views={"left": views["left"]})),
        ("four", front, dict(extra_views=views)),
    ]
    jobs += [("smooth" + str(i), axe, dict(smooth_iters=i)) for i in (3, 20)]
    jobs += [("parts" + str(i), character, dict(drop_parts_below=i)) for i in (0, 1, 3)]
    p.handoff.enabled = True
    before = gpu.find_llm_container()
    assert before and before.startswith(sys.argv[4])
    try:
        async with p.handoff.scope(16000) as lease:
            for name, path, kwargs in jobs:
                meta = output / (name + ".json")
                if meta.exists():
                    continue
                if (output / "stop_after_job").exists():
                    break
                print("Start", name, time.asctime(), flush=True)
                readings = []

                async def monitor():
                    while True:
                        readings.append(await asyncio.to_thread(gpu.free_gpu_mb))
                        await asyncio.sleep(2)

                task = asyncio.create_task(monitor())
                try:
                    response = await p.image_to_3d(
                        path, quality="draft", seed=77, level=False, identity_checked=True, **kwargs
                    )
                    data = json.loads(response[0].text)
                    assert data["triangles"] and data.get("preview_path"), data
                    data.update(min_free_mib=min(x for x in readings if x is not None))
                    core.atomic(meta, data)
                    print(name, data["triangles"], data.get("parts"), data["timing_s"], flush=True)
                finally:
                    task.cancel()
        print(lease.report, flush=True)
    finally:
        await p.comfy.close()


if __name__ == "__main__":
    asyncio.run(experiment(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
