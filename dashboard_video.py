"""Only verified Studio renders are playable. Prompts and local source paths stay out of state."""

import re, time, statistics, threading, subprocess
from pathlib import Path
import asset_core as core
import studio as s

GUARD = threading.Lock()


def recent(kind, name, limit):
    files = sorted((s.ROOT / kind).glob("*/" + name), key=lambda f: f.stat().st_mtime, reverse=True)
    for file in files[:limit]:
        try:
            rec = s.read(file)
            if (
                not isinstance(rec, dict)
                or rec.get("key") != file.parent.name
                or not re.fullmatch("[a-f0-9]{32}", rec["key"])
            ):
                continue
            if not isinstance(rec.get("status"), str) or not all(
                isinstance(rec.get(k), (float, int)) for k in ("created", "updated")
            ):
                continue
            if not isinstance(rec.get("plan", {}), dict) or not isinstance(rec.get("vram", {}), dict):
                continue
            if not isinstance(rec.get("shots", []), list) or not all(
                isinstance(t, dict) and "status" in t for t in rec.get("shots", [])
            ):
                continue
            yield rec
        except (ValueError, OSError, KeyError, TypeError):
            continue


def estimate(row, history):
    p = row.get("plan", {})
    vals = [
        x["elapsed_s"]
        for x in history
        if x.get("status") == "complete"
        and x.get("elapsed_s")
        and all(p.get(k) == x.get("plan", {}).get(k) for k in ("mode", "width", "height", "frames", "steps"))
    ]
    if vals:
        return round(statistics.median(vals)), len(vals)
    return None, 0


def state():
    clips = list(recent("videos", "job.json", 60))
    records = list(recent("shot_lists", "run.json", 24))
    now = time.time()
    logs = {}
    files = sorted((s.ROOT / "jobs").glob("*/job.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    for file in files[:30]:
        try:
            log = s.read(file)
            if isinstance(log, dict) and isinstance(log.get("video_key"), str):
                logs.setdefault(log["video_key"], log)
        except (ValueError, OSError):
            pass
    items = []
    for data in clips + records:
        series = "shots" in data
        p = data.get("plan", {})
        if series and data["status"] == "complete" and "file" not in data:
            continue
        log = logs.get(data["key"], {})
        status = data["status"]
        sec = now - data["created"]
        active = status in ("running", "submitting", "validating", "waiting", "preparing")
        if active and now - max(data["updated"], log.get("updated", 0)) > 5400:
            status = "check"
            active = False
        steps = p.get("steps")
        prog = log.get("progress") or []
        done = total = None
        if series:
            total = len(data["shots"])
            done = sum(e["status"] == "complete" for e in data["shots"])
        elif (
            isinstance(prog, list)
            and len(prog) == 2
            and all(type(v) in (int, float) for v in prog)
            and prog[1]
        ):
            done, total = prog
        est, matches = estimate(data, clips) if active and not series else (None, 0)
        playable = status == "complete" and bool(data.get("sha256"))
        items.append(
            dict(
                key=data["key"],
                status=status,
                active=active,
                playable=playable,
                series=series,
                kind=data.get("kind") or p.get("mode", "clip"),
                quality=p.get("quality", ""),
                steps=steps,
                created=data["created"],
                completed=done,
                total=total,
                width=data.get("width", p.get("width")),
                height=data.get("height", p.get("height")),
                seconds=data.get("seconds", round(p.get("frames", 0) / 24, 2)),
                elapsed=round(sec if active else data.get("elapsed_s", 0)),
                peak=data.get("vram", {}).get("peak_used_mib"),
                remaining=max(0, round(est - sec)) if est else None,
                matches=matches,
            )
        )
    return sorted(items, key=lambda v: (v["active"], v["created"]), reverse=True)[:24]


def media(kind, key):
    if kind not in ("sequence", "clip"):
        raise ValueError("Invalid media type")
    root = s.folder("shot_lists" if kind == "sequence" else "videos", key)
    data = s.read(root / ("run.json" if kind == "sequence" else "job.json"))
    path = Path(data["file"]).resolve(strict=True)
    if data["key"] != key or data["status"] != "complete" or not path.is_relative_to(root):
        raise ValueError("Invalid media record")
    if kind == "clip" and path != root / "clip.mp4":
        raise ValueError("Bad filename")
    if kind == "sequence" and (
        path.name != "sequence.mp4" or not re.fullmatch(r"cut-[0-9a-f]{32}", path.parent.name)
    ):
        raise ValueError("Invalid timeline")
    fingerprint = core.digest(path)
    if fingerprint != data["sha256"]:
        raise ValueError("Changed video")
    out = s.folder("playback", key)
    target = out / (fingerprint + ".mp4")
    with GUARD:
        out.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            temp = out / (s.uid() + ".mp4")
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a?",
                        "-map_metadata",
                        "-1",
                        "-map_chapters",
                        "-1",
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(temp),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    check=True,
                    timeout=120,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    if target.is_symlink() or not target.resolve().is_relative_to(out):
        raise ValueError("Unexpected preview")
    return target


def stream(handler):
    match = re.fullmatch("/video/(clip|sequence)/([0-9a-f]{32})", handler.path)
    if not match or handler.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
        return handler.reply({}, status=404)
    try:
        target = media(*match.groups())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return handler.reply({}, status=404)
    size = target.stat().st_size
    header = handler.headers.get("Range")
    start, end = 0, size - 1
    if header:
        r = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", header)
        if not r or not any(r.groups()):
            return handler.reply({}, status=416)
        if not r[1]:
            start = max(0, size - int(r[2]))
        else:
            start = int(r[1])
            if r[2]:
                end = min(end, int(r[2]))
        if start > end:
            return handler.reply({}, status=416)
    handler.send_response(206 if header else 200)
    handler.send_header("Content-Type", "video/mp4")
    handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Accept-Ranges", "bytes")
    if header:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.send_header("Content-Length", str(end - start + 1))
    handler.end_headers()
    try:
        with target.open("rb") as file:
            file.seek(start)
            left = end - start + 1
            while left:
                data = file.read(min(left, 1024 * 256))
                if not data:
                    break
                handler.wfile.write(data)
                left -= len(data)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        pass
