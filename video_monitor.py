"""Long-running video observation. This module never submits or cancels a ComfyUI job."""

import asyncio, contextlib, time
import httpx
from websockets.exceptions import ConnectionClosed
from pathlib import Path
import asset_core as core

WINDOW = 7200
PULSE = 20
DISCONNECTED = 300


class Watch:
    def __init__(self, engine, directory):
        self.path = Path(directory) / "monitor.json"
        self.key = self.path.parent.name
        self.context = engine.progress_context() if getattr(engine, "progress_context", None) else None
        self.start = time.monotonic()
        self.last = {}
        self.dirty = asyncio.Event()
        self.stopping = False

    def event(self, done=None, total=None, node=None):
        if node is not None:
            self.last = dict(stage="executing", node=str(node))
        elif type(done) in (float, int) and total:
            self.last = dict(stage="sampling", step=done, total=total)
        else:
            self.last = dict(stage="checking output")
        self.dirty.set()

    async def pulse(self):
        n = 0
        while not self.stopping:
            self.dirty.clear()
            elapsed = int(time.monotonic() - self.start)
            record = dict(updated=time.time(), elapsed_s=elapsed, **self.last)
            with contextlib.suppress(OSError):
                core.atomic(self.path, record)
            if self.context:
                state = self.last.get("stage", "waiting")
                if "step" in self.last:
                    state = f"step {self.last['step']} of {self.last['total']}"
                n += 1
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self.context.report_progress(
                            progress=n, message=f"H3 {self.key[:8]} · {state} · {elapsed}s elapsed"
                        ),
                        3,
                    )
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.dirty.wait(), PULSE)
            await asyncio.sleep(0.1)

    async def __aenter__(self):
        self.activity = asyncio.create_task(self.pulse())
        return self.event

    async def __aexit__(self, *exc):
        self.stopping = True
        self.dirty.set()
        self.activity.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.activity


async def wait(client, ws, key, callback, timeout=WINDOW):
    """Prefer node events. Reconcile the same ID from history even if a socket silently stalls."""
    start = time.monotonic()
    deadline = start + timeout
    disconnected = None
    task = (
        asyncio.create_task(client._listen_for_completion(ws, key, callback, timeout=timeout))
        if ws is not None
        else None
    )
    try:
        while True:
            delay = min(PULSE if task else 4, max(0, deadline - time.monotonic()))
            if task:
                await asyncio.wait({task}, timeout=delay)
                if task.done():
                    try:
                        result = task.result()
                        if result:
                            return result
                    except (
                        ConnectionClosed,
                        TimeoutError,
                        OSError,
                        httpx.TransportError,
                    ):
                        pass
                    task = None
            else:
                await asyncio.sleep(delay)
            try:
                entry = await client.get_history(key)
                if entry:
                    return entry
                if time.monotonic() >= deadline:
                    q = await client.get_queue_status()
                    if not any(
                        row[1] == key
                        for name in ("queue_running", "queue_pending")
                        for row in q.get(name, [])
                    ):
                        raise RuntimeError(
                            f"No final history for video {key}. Check the saved job before retrying."
                        )
                    # The server confirms continued work. Keep the GPU reserved and monitor it.
                    deadline = time.monotonic() + 300
                disconnected = None
            except (httpx.TransportError, OSError):
                now = time.monotonic()
                if disconnected is None:
                    disconnected = now
                if now - disconnected >= DISCONNECTED:
                    raise RuntimeError(
                        f"Lost video connection for {key}. Check the queue and video_job before retrying."
                    )
                deadline = max(deadline, now + 5)
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
