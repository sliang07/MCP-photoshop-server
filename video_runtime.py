"""GPU sampling, exclusive video reservations and explicit recovery for local H3 jobs."""

import asyncio, time, subprocess, shutil, contextlib
from urllib.parse import urlsplit
from typing import Literal
import gpu_handoff as gpu
import studio as s
import video_lora
import asset_core as core

MIN_FREE = 29000


def sample():
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        used, free, busy = map(int, r.stdout.splitlines()[0].split(","))
        return (time.time(), used, free, busy)
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return None


def metrics(rows):
    if not rows:
        return {"samples": 0}
    return dict(
        samples=len(rows),
        peak_used_mib=max(row[1] for row in rows),
        min_free_mib=min(row[2] for row in rows),
        mean_utilization_pct=round(sum(row[3] for row in rows) / len(rows), 1),
    )


async def trace(folder, stop, rows):
    with (folder / "vram.csv").open("w", encoding="ascii") as file:
        file.write("epoch_s,used_mib,free_mib,util_pct\n")
        while True:
            row = await asyncio.to_thread(sample)
            if row:
                rows.append(row)
                file.write(",".join(map(str, row)) + "\n")
                file.flush()
            if stop.is_set():
                break
            try:
                await asyncio.wait_for(stop.wait(), 0.4)
            except asyncio.TimeoutError:
                pass


async def idle(client):
    q = await client.get_queue_status()
    return all(isinstance(q.get(k), list) and not q[k] for k in ("queue_running", "queue_pending"))


async def release(client):
    if not await idle(client):
        return False
    await client.free_memory()
    for _ in range(24):
        await asyncio.sleep(0.5)
        free = await asyncio.to_thread(gpu.free_gpu_mb)
        if free is not None and free >= MIN_FREE:
            return True
    return False


def check_env(client):
    if urlsplit(client.base_url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Local ComfyUI required")
    if not all(shutil.which(t) for t in ("ffmpeg", "ffprobe", "nvidia-smi")):
        raise RuntimeError("Install ffmpeg, ffprobe and NVIDIA tools first")


@contextlib.asynccontextmanager
async def reservation(engine):
    c = engine.client
    check_env(c)
    start = time.monotonic()
    stats = {}
    async with engine.queue:
        stats["queue_s"] = round(time.monotonic() - start, 3)
        stats["free_before_mib"] = await asyncio.to_thread(gpu.free_gpu_mb)
        warm = await c.is_running()
        owned = bool(c._comfyui_process and c._comfyui_process.poll() is None)
        if warm:
            if not await idle(c):
                raise RuntimeError("ComfyUI has queued work. Video deferred before pausing any model.")
            if owned and (stats["free_before_mib"] or 0) < MIN_FREE:
                await c.free_memory()
                await asyncio.sleep(1.5)
        if not engine.handoff.enabled:
            raise RuntimeError("Video requires managed VRAM handoff. Enable LLM_HANDOFF before submitting.")
        async with engine.handoff.scope(MIN_FREE, video=True) as lease:
            await engine.handoff.ensure()
            stats["verified_target"] = await gpu.verify_video_scope()
            stats["pause_s"] = getattr(lease, "pause_s", 0)
            stats["free_after_pause_mib"] = await asyncio.to_thread(gpu.free_gpu_mb)
            if (stats["free_after_pause_mib"] or 0) < MIN_FREE:
                raise RuntimeError("Insufficient memory for H3. Nothing submitted.")
            ready = time.monotonic()
            await c.start_comfyui()
            stats.update(startup_s=round(time.monotonic() - ready, 3), external=warm and not owned)
            if not await idle(c):
                raise RuntimeError("ComfyUI became busy. Video deferred.")
            try:
                yield stats
            finally:
                finished = time.monotonic()
                # Only unload after a Studio run and an empty queue. Keep a user's ComfyUI process alive.
                if not engine.handoff._state or c._comfyui_process is None:
                    with contextlib.suppress(Exception):
                        stats["released"] = await release(c)
                stats["release_s"] = round(time.monotonic() - finished, 3)
                restore = time.monotonic()
        stats["restore_s"] = round(time.monotonic() - restore, 3)
        stats["handoff"] = getattr(lease, "report", None)
        stats["free_returned_mib"] = await asyncio.to_thread(gpu.free_gpu_mb)
        stats["wall_s"] = round(time.monotonic() - start, 3)


def record_stats(data, stats):
    p = s.folder("videos", data["key"]) / "job.json"
    core.atomic(p, dict(s.read(p), reservation=stats))
    return dict(data, reservation=stats)


def summary(state):
    public = (
        "key",
        "created",
        "status",
        "file",
        "source",
        "frames",
        "seconds",
        "width",
        "height",
        "fps",
        "sha256",
        "job_id",
        "prompt_id",
        "elapsed_s",
        "vram",
        "reservation",
        "failure",
        "advice",
    )
    return {k: state[k] for k in public if k in state} | video_lora.summary(state.get("plan", {}))


def video_log(key):
    for path in sorted((s.ROOT / "jobs").glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        data = s.read(path)
        if data.get("video_key") == key:
            return data
    return {}


async def recover(engine, key):
    import video_h3 as video

    folder = video.spec(key)
    data = s.read(folder / "job.json")
    if data["status"] == "complete":
        if not (folder / "clip.mp4").exists():
            restored = await asyncio.to_thread(video.save_result, folder, engine.output, data["plan"])
            if restored["sha256"] != data["sha256"]:
                raise ValueError("Recovery source has changed")
        if core.digest(folder / "clip.mp4") != data["sha256"]:
            raise ValueError("Saved clip has changed")
        return summary(data)
    log = video_log(key)
    reply = summary(data)
    pulse = folder / "monitor.json"
    if pulse.is_file():
        with contextlib.suppress(OSError,ValueError):
            reply["monitor"] = s.read(pulse)
    if log:
        reply.update(job_id=log["id"], prompt_id=log.get("prompt_id"), progress=log.get("progress"))
    if data["status"] == "oom":
        return reply
    if log.get("status") == "oom":
        data.update(status="oom", advice="Offer a smaller draft with permission.")
        core.atomic(folder / "job.json", data)
        return summary(data)
    if await engine.client.is_running():
        q = await engine.client.get_queue_status()
        for field in ("queue_running", "queue_pending"):
            for row in q.get(field, []):
                if row[1] == log.get("prompt_id") or any(
                    n.get("inputs", {}).get("filename_prefix") == "video/Studio/" + key
                    for n in row[2].values()
                ):
                    return dict(reply, status=field, prompt_id=row[1])
        if log.get("prompt_id"):
            try:
                history = await engine.client.get_history(log["prompt_id"])
                if history:
                    reply["history_seen"] = True
            except RuntimeError as error:
                reply["history_error"] = True
                if "out of memory" in str(error).lower() or "outofmemoryerror" in str(error).lower():
                    data.update(status="oom", advice="Offer a smaller draft with permission.")
                    core.atomic(folder / "job.json", data)
                    return summary(data)
    try:
        result = await asyncio.to_thread(video.save_result, folder, engine.output, data["plan"])
    except (OSError, ValueError):
        return dict(
            reply, advice="No validated clip yet. Check queue and history. Do not resubmit an uncertain job."
        )
    data.update(result, status="complete", recovered=True, updated=time.time())
    core.atomic(folder / "job.json", data)
    return summary(data)


def register(app, engine):
    @app.tool()
    async def video_job(
        key: str = "", action: Literal["status", "recover", "smaller_draft"] = "status"
    ) -> dict:
        """List video jobs or recover a saved MP4 without resubmitting. After a confirmed OOM only, smaller_draft submits one new lower-cost attempt when the user agrees."""
        import video_h3 as v

        if not key:
            paths = sorted(
                (s.ROOT / "videos").glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            return dict(jobs=[summary(s.read(p)) for p in paths[:20]])
        folder = v.spec(key)
        if action in ("recover", "status"):
            return await recover(engine, key)
        state = s.read(folder / "job.json")
        if state["status"] != "oom":
            raise ValueError("Use recovery first. Only confirmed OOM jobs can use this action.")
        old = state["plan"]
        factor = min(1, 512 / max(old["width"], old["height"]))
        new = dict(
            old,
            quality="draft",
            steps=12 if old["mode"] == "reference" else 4,
            frames=min(39, old["frames"]),
            requested_seconds=min(1.5, old["requested_seconds"]),
            width=max(128, int(old["width"] * factor / 32) * 32),
            height=max(128, int(old["height"] * factor / 32) * 32),
            retry_of=key,
        )
        if (
            new["frames"] * new["width"] * new["height"] * new["steps"]
            >= old["frames"] * old["width"] * old["height"] * old["steps"]
        ):
            raise ValueError("Already a small draft. Free VRAM before trying another job.")
        with (folder / "retry").open("x"):
            pass
        return await engine.generate(new)
