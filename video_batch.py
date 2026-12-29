"""Serialize approved shots under one GPU reservation, with one durable key per shot."""

import asyncio, time
from typing import Literal
import asset_core as core
import studio as s
import video_runtime as rt
import video_lora


def create(shots, kind="batch", **extra):
    from video_h3 import prepare

    if not 1 <= len(shots) <= 24:
        raise ValueError("Use one to 24 shots with generate_video arguments")
    entries = []
    for n, args in enumerate(shots):
        try:
            plan = prepare(**args)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Shot {n + 1}: {exc}") from exc
        entries.append(dict(key=s.uid(), plan=plan, status="pending"))
    key = s.uid()
    info = dict(key=key, kind=kind, created=time.time(), status="planned", shots=entries, **extra)
    save(info)
    return info


def save(info):
    info["updated"] = time.time()
    core.atomic(s.folder("shot_lists", info["key"]) / "run.json", info)


def report(info):
    result = {k: v for k, v in info.items() if k not in ("shots", "notes", "brief")}
    result["shots"] = [
        dict(
            key=e["key"],
            status=e["status"],
            mode=e["plan"]["mode"],
            seed=e["plan"]["seed"],
            frames=e["plan"]["frames"],
            steps=e["plan"]["steps"],
            **video_lora.summary(e["plan"]),
            **{
                k: v
                for k, v in e.get("result", {}).items()
                if k in ("file", "sha256", "vram", "elapsed_s", "job_id", "prompt_id")
            },
        )
        for e in info["shots"]
    ]
    return result


async def execute(engine, info, adapt=None, limit=0):
    from video_h3 import spec, check_plan

    directory = s.folder("shot_lists", info["key"])
    from gpu_handoff import FileLock

    lock = FileLock(directory / "run.lock")
    if not lock.try_acquire():
        raise ValueError("This shot list is already running")
    try:
        info = s.read(directory / "run.json")
        pending = []
        for idx, item in enumerate(info["shots"]):
            if (spec(item["key"]) / "job.json").exists():
                saved = await rt.recover(engine, item["key"])
                if saved["status"] != "complete":
                    raise RuntimeError(f"Check video_job {item['key']} first. No duplicate submission.")
                item.update(status="complete", result=saved)
            elif item["status"] == "pending":
                check_plan(item["plan"])
                pending.append(idx)
            else:
                raise RuntimeError("Uncertain job. Inspect saved outputs first.")
        if not pending:
            info.update(status="complete")
            save(info)
            return info
        info["status"] = "waiting"
        save(info)
        async with rt.reservation(engine) as stats:
            prev = None
            for index in pending[:limit] if limit else pending:
                row = info["shots"][index]
                plan = row["plan"]
                if adapt:
                    plan = await adapt(info, index, plan)
                if prev and prev != plan["model"]:
                    if not await rt.release(engine.client):
                        raise RuntimeError("GPU not free after model switch. Remaining shots kept pending.")
                if prev and not await rt.idle(engine.client):
                    raise RuntimeError("ComfyUI received other work. Remaining shots kept pending.")
                info.update(current=index + 1, status="running")
                row.update(status="running")
                save(info)
                data = await engine.shot(plan, key=row["key"])
                row.update(status="complete", result=data)
                save(info)
                prev = plan["model"]
        info.setdefault("reservations", []).append(stats)
        info.update(status="paused" if limit and len(pending) > limit else "complete", reservation=stats)
        save(info)
        return info
    except BaseException as exc:
        info["status"] = "interrupted"
        save(info)
        if isinstance(exc, Exception):
            raise RuntimeError(f"Shot list {info['key']}. {str(exc)[:500]}") from exc
        raise
    finally:
        lock.release()


def register(app, engine):
    @app.tool()
    async def video_batch(
        shots: list[dict] | None = None, action: Literal["run", "status", "resume"] = "run", key: str = ""
    ) -> dict:
        """Run an ordered list of 1–24 generate_video argument dictionaries with one pause and restoration. Check status or resume by shot-list key. Never resubmits uncertain or completed work."""
        if action == "run":
            if key:
                raise ValueError("To continue an existing list use resume")
            info = await asyncio.to_thread(create, shots or [])
        else:
            info = s.read(s.folder("shot_lists", key) / "run.json")
            if info["kind"] != "batch":
                raise ValueError("Choose a batch key")
            if action == "status":
                return report(info)
        return report(await execute(engine, info))
