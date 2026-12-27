"""Replay one real saved GLB with only Comfy submission mocked. Verify automatic checkpoint."""

from pathlib import Path
import sys, json, asyncio, shutil
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pixal3d_server as p
import studio, asset_core as core


async def replay(folder):
    result = studio.read(folder / "front.json")
    path = folder / "replay.glb"
    if path.exists():
        raise FileExistsError(path)
    shutil.copyfile(result["glb_path"], path)
    with (
        patch.object(p.comfy, "upload_image", AsyncMock(return_value="test.png")),
        patch.object(p.comfy, "run_workflow_and_wait", AsyncMock(return_value={})),
        patch.object(p, "read_result", return_value=(path, result["triangles"])),
    ):
        response = await p.image_to_3d(
            str(folder / "front.png"), quality="draft", level=False, seed=77, save_blend=True
        )
    data = json.loads(response[0].text)
    print(data.get("checkpoint_error"), flush=True)
    info = studio.record(data["revision"])
    assert info["recipe"]["seeds"] == studio.read(Path(result["recipe"]))["seeds"]
    assert info["reference_hash"] == core.digest(folder / "front.png")
    assert core.digest(path) == core.digest(result["glb_path"])
    assert Path(data["blend_path"]).exists()
    print("Verified initial project", info["revision"], flush=True)


if __name__ == "__main__":
    asyncio.run(replay(Path(sys.argv[1])))
