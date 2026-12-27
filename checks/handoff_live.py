"""Real shared-model handoff and isolated, tiny local Comfy job."""

import asyncio, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_handoff as gpu
import pixal3d_server as p
import joblog
import studio as s
import asset_core as core


async def check():
    p.handoff.enabled = True
    before = gpu.find_llm_container()
    assert before and before.startswith(sys.argv[1])
    assert not await p.comfy.is_running()
    try:
        async with p.handoff.scope(16000) as session:
            await p.comfy.start_comfyui()
            info = await p.comfy.get_object_info()
            schema = info["Pixal3DMultiViewConditioning"]
            core.atomic(
                s.ROOT / "schema.json",
                {
                    k: info[k]
                    for k in (
                        "Pixal3DMultiViewConditioning",
                        "JoinImageWithAlpha",
                        "LoadImage",
                        "ImageScale",
                        "SaveImage",
                    )
                },
            )
            print("Actual named inputs", list(schema["input"]["optional"]), flush=True)
            assert all(n["class_type"] in info for n in p.load_graph().values())
            result = await p.comfy.run_workflow_and_wait(
                {
                    "1": {
                        "class_type": "EmptyImage",
                        "inputs": dict(width=64, height=64, batch_size=1, color=0x8899AA),
                    },
                    "2": {"class_type": "PreviewImage", "inputs": dict(images=["1", 0])},
                }
            )
            assert result["outputs"]["2"]["images"]
            report = await joblog.reconcile(p.comfy, result["_job_id"], p.OUTPUT, p.read_result)
            print(report["id"], report["status"], flush=True)
        print(session.report, flush=True)
        assert before == gpu.find_llm_container() and "running again" in session.report
    finally:
        await p.comfy.close()


if __name__ == "__main__":
    asyncio.run(check())
