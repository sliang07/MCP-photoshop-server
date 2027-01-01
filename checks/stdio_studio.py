"""Exercise exactly the configured Pixal3D stdio command without GPU submissions."""

import asyncio, json, sys, os
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(config, revision):
    entry = json.loads(Path(config).read_text("utf-8-sig"))["mcpServers"]["pixal3d"]
    env = {**entry.get("env", {}), "CREATIVE_ROOT": os.environ["CREATIVE_ROOT"]}
    server = StdioServerParameters(command=entry["command"], args=entry["args"], env=env)
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        names = [tool.name for tool in (await session.list_tools()).tools]
        print(names, flush=True)
        required = {
            "pixal3d_status",
            "gpu_status_local",
            "image_to_3d",
            "live_import_code",
            "asset_revision",
            "inspect_asset",
            "review_asset",
            "review_loop",
            "recover_job",
            "select_sources",
            "concept_to_draft",
            "orbit_references",
            "asset_library",
            "creative_memory",
            "studio_approval",
            "prepare_asset",
            "export_asset",
            "rig_character",
            "assemble_scene",
            "video_status",
            "video_job",
            "generate_video",
            "video_batch",
            "storyboard_video",
            "review_video",
            "blender_to_video",
            "draft_with_gemma",
            "write_with_glimmer",
        }
        assert required.issubset(names), sorted(required.difference(names))

        async def call(name, **kwargs):
            result = await session.call_tool(name, kwargs)
            if result.isError:
                raise ValueError(result.content[0].text[:400])
            return result.structuredContent or json.loads(result.content[0].text)

        status = await call("pixal3d_status")
        assert (
            status["ready"]
            and status["blender_available"]
            and not any(m["warning"] for m in status["prompt_sources"].values())
        )
        checkpoint = await call("asset_revision", action="show", revision=revision)
        info = await call("inspect_asset", revision=revision)
        assert info["sha256"] == checkpoint["sha256"]
        print("Stdio verification", info["summary"], flush=True)
        assert "jobs" in await call("recover_job")
        video = await call("video_status", include_prompt_guide=True)
        assert video["ffmpeg"] and video["handoff_enabled"] and all(video["models"].values())
        assert video["video_guide"]["text"].strip() and video["fps"] == 24
        assert "jobs" in await call("video_job")
        print("H3 stdio, model files, handoff, video guide and job list OK", flush=True)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
