"""Storyboard and resume sequential H3 shots. Continue with the exact previous decoded frame."""

from pathlib import Path
from typing import Literal
import asyncio
from PIL import Image
import numpy as np
import asset_core as core
import studio as s
import video_batch as batch
import video_h3 as h
import video_review as vr


def directory(key):
    return s.folder("shot_lists", key)


def make(scenes, brief="", width=864, height=480, quality="draft", seed=None, opening_key="", audio=False):
    if not 1 <= len(scenes) <= 24:
        raise ValueError("Choose one to 24 scenes")
    base = None
    if opening_key:
        f = vr.read_clip(key=opening_key)
        base = s.read(f.parent / "job.json")
        if (width, height, audio) != (base["width"], base["height"], base["audio"]):
            raise ValueError("Match the opening clip dimensions and audio setting")
    plans = []
    cuts = []
    for i, row in enumerate(scenes):
        data = dict(row)
        link = data.pop("transition", "continue" if i or base else "cut")
        if link not in ("continue", "cut") or link == "continue" and not (i or base):
            raise ValueError("Use a cut first or choose an opening clip")
        if link == "continue" and any(
            data.get(k) for k in ["first_frame", "references", "reference_video", "last_frame"]
        ):
            raise ValueError(
                "Continue takes its anchor from the previous shot. For new references choose a cut."
            )
        if not data.get("prompt", "").strip():
            raise ValueError("Describe every shot")
        data["prompt"] = (brief.strip() + " " + data["prompt"].strip()).strip()
        data.update(width=width, height=height, quality=quality, audio=audio)
        if seed is not None:
            data.setdefault("seed", (seed + i) % 2**63)
        plans.append(data)
        cuts.append(link)
    info = batch.create(plans, kind="storyboard", brief=brief)
    for row, link in zip(info["shots"], cuts):
        row["transition"] = link
    if base:
        info["shots"].insert(
            0, dict(key=opening_key, plan=base["plan"], transition="opening", status="complete", result=base)
        )
    cursor = 0
    for row in info["shots"]:
        row["start_frame"] = cursor
        cursor += row["plan"]["frames"] - int(row["transition"] == "continue")
    info.update(expected_frames=cursor, seconds=round(cursor / 24, 4))
    batch.save(info)
    return info


def extract(path, index, dest):
    h.command(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            str(dest),
        ]
    )
    with Image.open(dest) as img:
        img.verify()


async def anchor(info, index, plan):
    if info["shots"][index]["transition"] != "continue":
        return plan
    prev = info["shots"][index - 1]
    clip = vr.read_clip(key=prev["key"])
    frame = directory(info["key"]) / f"anchor-{index:02d}.png"
    await asyncio.to_thread(extract, clip, prev["plan"]["frames"] - 1, frame)
    return dict(
        plan,
        mode="image",
        model="fl2va",
        inputs={"first_frame": str(frame)},
        hashes={"first_frame": core.digest(frame)},
        previous=prev["key"],
    )


def assemble(info):
    from gpu_handoff import FileLock

    d = directory(info["key"])
    lock = FileLock(d / "assemble.lock")
    if not lock.try_acquire():
        raise ValueError("Already assembling this storyboard")
    try:
        info = s.read(d / "run.json")
        if info["status"] != "complete":
            raise ValueError("Complete all shots before assembly")
        if info.get("file") and Path(info["file"]).is_file() and core.digest(info["file"]) == info["sha256"]:
            return info
        target = d / ("cut-" + s.uid())
        target.mkdir()
        args = ["ffmpeg", "-nostdin", "-v", "error"]
        audio = info["shots"][0]["plan"]["audio"]
        fxs = []
        streams = []
        timeline = []
        for i, row in enumerate(info["shots"]):
            path = vr.read_clip(key=row["key"])
            args += ["-i", str(path)]
            trim = int(row["transition"] == "continue")
            fxs.append(f"[{i}:v]trim=start_frame={trim},setpts=PTS-STARTPTS[v{i}]")
            streams.append(f"[v{i}]")
            if audio:
                fxs.append(
                    f"[{i}:a]apad,atrim=start={trim / 24}:end={row['plan']['frames'] / 24},asetpts=PTS-STARTPTS[a{i}]"
                )
                streams.append(f"[a{i}]")
            timeline.append(
                dict(
                    index=i + 1,
                    key=row["key"],
                    start_frame=row["start_frame"],
                    transition=row["transition"],
                    trim=trim,
                )
            )
        fxs.append(
            "".join(streams) + f"concat=n={len(timeline)}:v=1:a={int(audio)}[out]" + ("[a]" if audio else "")
        )
        dest = target / "sequence.mp4"
        args += ["-filter_complex", ";".join(fxs), "-map", "[out]"]
        if audio:
            args += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
        h.command(
            args
            + [
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            timeout=900,
        )
        meta = h.probe(dest)
        if meta["frames"] != info["expected_frames"] or meta["fps"] != 24 or meta["audio"] != audio:
            raise ValueError("Timeline length, audio or FPS differs from plan")
        checks = []
        panels = []
        for row in timeline[1:]:
            frame = row["start_frame"]
            pair = []
            for n in (frame - 1, frame):
                file = target / f"join-{n:05d}.png"
                extract(dest, n, file)
                panels.append((file, f"Frame {n}   /   {row['transition']}"))
                with Image.open(file) as im:
                    pair.append(np.array(im.convert("RGB"), dtype=np.int16))
            delta = float(np.abs(pair[1] - pair[0]).mean())
            checks.append(
                dict(
                    frame=frame,
                    mean_change=round(delta, 2),
                    inspect=row["transition"] == "continue" and delta > 18,
                )
            )
        if panels:
            info["joins"] = vr.grid(panels[:24], target / "joins.jpg")
        info["seams"] = checks
        info["timeline"] = timeline
        check = vr.describe(dest, target / "review")
        info.update(file=str(dest), sheet=check["sheet"], sha256=core.digest(dest), **meta)
        batch.save(info)
        return info
    finally:
        lock.release()


def register(app, engine):
    @app.tool()
    async def storyboard_video(
        action: Literal["plan", "run", "resume", "status", "assemble"],
        key: str = "",
        scenes: list[dict] | None = None,
        brief: str = "",
        width: int = 864,
        height: int = 480,
        quality: Literal["draft", "final"] = "draft",
        seed: int | None = None,
        opening_key: str = "",
        audio: bool = False,
        max_new: int = 0,
    ):
        """Plan first with a shared visual brief and ordered scenes {prompt,seconds,transition:cut/continue}. Optional existing opening_key. Continue anchors on the prior last frame. Run by plan key, optionally limit max_new for review. Resume completed shots without rerunning them. Final cut is automatic."""
        if action == "plan":
            if key:
                raise ValueError("Leave key empty for a new storyboard")
            info = await asyncio.to_thread(
                make, scenes or [], brief, width, height, quality, seed, opening_key, audio
            )
        else:
            info = s.read(directory(key) / "run.json")
            if info["kind"] != "storyboard" or scenes:
                raise ValueError("Supply a storyboard key, no additional scenes")
            if action in ("run", "resume"):
                if not 0 <= max_new <= 24:
                    raise ValueError("Use 0 for all or 1–24 new shots")
                info = await batch.execute(engine, info, anchor, limit=max_new)
            if action == "assemble" or (action in ("run", "resume") and info["status"] == "complete"):
                info = await asyncio.to_thread(assemble, info)
        result = batch.report(info)
        result["plan_file"] = str(directory(info["key"]) / "run.json")
        for brief_row, full in zip(result["shots"], info["shots"]):
            brief_row.update(transition=full["transition"], start_frame=full["start_frame"])
            if full["transition"] == "continue":
                brief_row["mode"] = "image"
        return result
