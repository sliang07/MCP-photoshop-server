"""Opt-in live demonstration of the single-reservation route."""

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pixal3d_server as p
import studio
import gpu_handoff as gpu
import asset_core as core


async def run():
    container = gpu.find_llm_container()
    assert container and container.startswith(sys.argv[1])
    p.handoff.enabled = True
    try:
        result = await p.app.call_tool(
            "concept_to_draft",
            dict(
                prompt=(
                    "An isolated antique forged iron blacksmith's anvil, polished battered face, pointed horn "
                    "to the left and flared square feet, small three-quarter top view of a single whole "
                    "anvil centered on a pure white seamless background, a wide empty white margin on every "
                    "side, diffuse studio lighting, crisp detailed hand-painted fantasy game prop."
                ),
                model="krea2",
                candidates=1,
                seed=2417,
                allow_automatic_selection=True,
            ),
        )
        summaries = [json.loads(i.text) for i in result if i.type == "text"]
        core.atomic(studio.ROOT / "anvil-run.json", summaries)
        print([(x.get("triangles"), x.get("total_seconds"), x.get("selected")) for x in summaries])
        assert container == gpu.find_llm_container()
        assert any(x.get("triangles") for x in summaries) or summaries[0]["ranked"][0]["reject"]
    finally:
        await p.comfy.close()


if __name__ == "__main__":
    asyncio.run(run())
