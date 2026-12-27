"""Crash-visible ComfyUI work. Reconciliation never submits a prompt."""

import asyncio
import httpx
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import asset_core as core
import studio as s

BATCH = ContextVar("batch", default=None)


def images(history):
    if not isinstance(history, dict):
        return []
    return [
        dict(filename=i.get("filename"), subfolder=i.get("subfolder"), type=i.get("type"))
        for node in history.get("outputs", {}).values()
        for i in node.get("images", [])
        if isinstance(i, dict)
    ]


def enabled():
    return os.getenv("STUDIO_JOBS", "1") != "0"


class Run:
    def __init__(self, graph, client_id):
        self.key = s.uid()
        self.path = s.folder("jobs", self.key) / "job.json"
        self.started = time.monotonic()
        self.last_progress = 0
        self.node_class = {str(k): v.get("class_type", "") for k, v in graph.items()}
        self.current_node = self.since = self.first_node = self.submitted = None
        self.loader_s = self.execution_s = 0.0
        self.finished = False
        save = next((n for n in graph.values() if n.get("class_type") == "Save3DAdvanced"), None)
        film = next((n for n in graph.values() if n.get("class_type") == "SaveVideo"), None)
        self.data = dict(
            id=self.key,
            client_id=client_id,
            batch=BATCH.get(),
            start=time.time(),
            kind="pixal3d" if save else "video" if film else "image",
            video_key=Path(film["inputs"].get("filename_prefix", "")).name if film else None,
            prefix=save["inputs"].get("filename_prefix") if save else None,
            graph_hash=hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest(),
            seeds={
                k: v["inputs"][seed]
                for k, v in graph.items()
                for seed in ("seed", "noise_seed")
                if seed in v.get("inputs", {})
            },
        )
        self.write(status="starting")

    def write(self, **kwargs):
        self.data.update(**kwargs, updated=time.time(), elapsed_s=round(time.monotonic() - self.started, 3))
        core.atomic(self.path, self.data)

    def node_timing(self):
        # Node events include overhead. Models may also move to the GPU lazily inside samplers.
        if self.first_node is None or not self.finished:
            return {"coverage": "unavailable", "loader_nodes": None, "other_nodes": None}
        return {
            "coverage": "websocket node intervals",
            "loader_nodes": round(self.loader_s, 3),
            "other_nodes": round(self.execution_s, 3),
            "submission_to_first_node": round(self.first_node - self.submitted, 3)
            if self.submitted is not None
            else None,
        }

    def progress(self, *args):
        now = time.monotonic()
        if len(args) == 3 and args[:2] == (None, None):
            if self.current_node is not None:
                kind = self.node_class.get(self.current_node, "")
                if "Loader" in kind or (kind.startswith("Load") and "Model" in kind):
                    self.loader_s += now - self.since
                else:
                    self.execution_s += now - self.since
            if args[2] is None:
                self.finished = True
                self.current_node = None
            else:
                if self.first_node is None:
                    self.first_node = now
                self.current_node, self.since = str(args[2]), now
        if now - self.last_progress >= 1:
            self.last_progress = now
            self.write(progress=list(args))

    def failure(self, error):
        if "out of memory" in str(error).lower() or "OutOfMemory" in str(error):
            self.write(status="oom", suggestion="Keep current outputs. Offer a draft or smaller image.")
        else:
            self.write(
                status="check" if self.data["status"] in ("submitting", "running") else "failed",
                failure=type(error).__name__,
            )


def jobs(limit=20):
    files = sorted((s.ROOT / "jobs").glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [s.read(f) for f in files[:limit]]


def update(key, **kwargs):
    if not key:
        return
    path = s.folder("jobs", key) / "job.json"
    core.atomic(path, dict(s.read(path), **kwargs, updated=time.time()))


async def reconcile(client, key, output, read_result):
    path = s.folder("jobs", key) / "job.json"
    d = s.read(path)
    prompt = d.get("prompt_id")
    prefix = d["prefix"]
    result = {}
    if prompt:
        try:
            history = await client.get_history(prompt)
            if history:
                if history.get("status", {}).get("status_str") == "error":
                    result["status"] = "failed"
                elif prefix:
                    glb, tris = read_result(history, prefix)
                    result = dict(status="generated", raw_glb_path=str(glb), triangles=tris)
                else:
                    result = dict(status="generated", images=images(history))
        except (OSError, TimeoutError, httpx.HTTPError):
            pass
    if not result:
        try:
            queue = await client.get_queue_status()
            for field in ("queue_running", "queue_pending"):
                for task in queue.get(field, []):
                    if prompt and task[1] == prompt:
                        result = dict(status=field, prompt_id=task[1])
                    elif not prompt and task[3].get("client_id") == d["client_id"]:
                        hashed = hashlib.sha256(json.dumps(task[2], sort_keys=True).encode()).hexdigest()
                        if hashed == d["graph_hash"]:
                            if result:
                                return dict(
                                    d, status="ambiguous", advice="More than one match. Do not resubmit."
                                )
                            result = dict(status=field, prompt_id=task[1])
        except Exception:
            pass
    if not result and prefix:
        directory = (output / Path(prefix).parent).resolve()
        if not directory.is_relative_to(output.resolve()):
            raise ValueError("Unexpected output path")
        candidates = list(directory.glob(Path(prefix).name + "_*.glb"))
        raw = [p for p in candidates if p.stem.split("_")[-1].isdigit()]
        if len(raw) == 1:
            h = {
                "outputs": {
                    "322": {
                        "3d": [dict(type="output", subfolder=str(Path(prefix).parent), filename=raw[0].name)]
                    }
                }
            }
            glb, tris = read_result(h, prefix)
            result = dict(status="generated", raw_glb_path=str(glb), triangles=tris)
    if result and d.get("status") != "complete":
        update(key, **result)
    else:
        result = dict(status=d["status"], advice="No new submission. Check queue and saved files.")
    return {**d, **result}


def register(app, client, output, read_result, preview, rotate, save):
    @app.tool()
    async def recover_job(job_id: str = "", action: str = "status") -> dict:
        """List recent image and Pixal jobs or reconcile one job_id against queue, history and disk. Actions status, preview, level or blend. Never regenerates."""
        if not job_id:
            return {"jobs": jobs()}
        d = await reconcile(client, job_id, output, read_result)
        if action == "status":
            return d
        if action not in ("preview", "level", "blend") or not d.get("raw_glb_path"):
            raise ValueError("Choose an existing 3D output and a supported recovery stage")
        src = core.local(
            d["raw_glb_path"] if action == "level" else d.get("glb_path") or d["raw_glb_path"], (".glb",)
        )
        directory = s.folder("recoveries", s.uid())
        directory.mkdir(parents=True)
        copy = directory / "recovered.glb"
        shutil.copyfile(src, copy)
        if action == "blend":
            data = {"blend_path": str(await asyncio.to_thread(save, copy))}
        else:
            path, report = await asyncio.to_thread(preview, copy, action == "level")
            data = {"preview_path": str(path)}
            if "rotation" in report:
                rotate(copy, report["rotation"])
                data["glb_path"] = str(copy)
        update(job_id, **data, recovered=action)
        return dict(job_id=job_id, **data)
