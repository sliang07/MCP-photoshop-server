"""Lend the GPU from a local LLM container to ComfyUI, then give it back.

A client such as Qwen Code waits for the tool result, so its local LLM is idle
while a generation tool runs. During that window this module:

1. finds the GPU container publishing the LLM port (never named in this repo),
2. waits until it is not answering any request, then stops it,
3. lets the tool run ComfyUI on the whole GPU,
4. closes ComfyUI, starts the same container and waits until it answers.

Nothing is stopped unless ComfyUI is about to start for a generation tool and
free GPU memory is below what that model needs. One lock file is shared by all
MCP server processes, so two of them never swap at the same time. Before the
container is stopped, a detached watchdog process starts. If this server dies,
the operating system releases the lock and the watchdog restarts the LLM.
"""

import asyncio
import contextlib
import contextvars
import functools
import inspect
import json
import logging
import logging.handlers
import msvcrt
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
from mcp.types import TextContent

from config import (
    LLM_HANDOFF_BUSY_WAIT, LLM_HANDOFF_DIR, LLM_HANDOFF_LOCK_WAIT, LLM_HANDOFF_PORT,
    LLM_HANDOFF_READY_TIMEOUT,
)

logger = logging.getLogger(__name__)

# Free GPU memory (MiB) each kind of work needs before the LLM may keep running.
NEED_MB = {"krea2": 18000, "qwen21": 24000, "anima": 10000, "minimax_h3": 29000,
           "upscale": 6000, "sam3": 6000}

STOP_GRACE = 30            # seconds docker waits before killing the LLM server
FOREGROUND_QUIET = 6       # longer than one log interval, so a request that just began is noticed
BACKGROUND_QUIET = 20      # idle seconds required before a background job takes the GPU
BACKGROUND_BUSY_WAIT = 1800
QUEUE_WAIT = 600           # longest wait for unrelated ComfyUI jobs before the LLM returns
HEARTBEAT = 15
HEARTBEAT_STALE = 300
LOG_TICK_STALE = 7         # the server logs activity every 5 s while a request runs
START_ATTEMPTS = 5

_scope = contextvars.ContextVar("gpu_handoff_scope", default=None)
_RUNNING = re.compile(r"\brunning (\d+)")


# ----------------------------------------------------------------------- #
#  Docker, GPU and server probes (blocking helpers run in worker threads)
# ----------------------------------------------------------------------- #

def _docker():
    found = shutil.which("docker")
    if found:
        return found
    for base, tail in (("LOCALAPPDATA", r"Programs\DockerDesktop\resources\bin\docker.exe"),
                       ("ProgramFiles", r"Docker\Docker\resources\bin\docker.exe")):
        candidate = Path(os.environ.get(base, "")) / tail
        if os.environ.get(base) and candidate.exists():
            return str(candidate)
    return None


def _run(args, timeout=30):
    """Run a command and return (exit code, combined output). Never raises for a failed command."""
    try:
        done = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout, text=True,
                              encoding="utf-8", errors="replace",
                              creationflags=subprocess.CREATE_NO_WINDOW)
        return done.returncode, done.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return -1, str(error)


def _docker_run(*args, timeout=30):
    docker = _docker()
    return _run([docker, *args], timeout) if docker else (-1, "docker was not found")


def find_llm_container():
    """Return the running GPU container that publishes the LLM port, or None."""
    code, out = _docker_run("ps", "--no-trunc", "--filter", f"publish={LLM_HANDOFF_PORT}", "--format", "{{.ID}}")
    if code:
        return None
    for container in out.split():
        code, devices = _docker_run("inspect", "--format", "{{json .HostConfig.DeviceRequests}}", container)
        if code == 0 and '"gpu"' in devices:
            return container
    code, row = _docker_run("ps","--no-trunc","--filter","name=^/claude-local-ninfer$",
        "--filter","label=local.ninfer.owner=claude-local","--filter","label=local.ninfer.handoff=1",
        "--format","{{.ID}} {{.Ports}}")
    match = re.fullmatch(r"([0-9a-f]{64}) 127\.0\.0\.1:(\d+)->8080/tcp",row.strip())
    if not code and match:
        return "private:"+match[1]+":"+match[2]
    return None


def _private(container):
    return re.fullmatch(r"private:([a-f0-9]{64}):(\d+)",container)


def video_target():
    """Only pause a known local NInfer server. Unknown or ambiguous workers must not be stopped."""
    code, rows = _docker_run("ps", "--no-trunc", "--format", "{{.ID}} {{.Names}} {{.Ports}}", timeout=8)
    if code:
        # On a host without a running Docker engine no container needs pausing.
        if not _docker() or re.search(r"cannot find the file specified|no such file or directory|is not running", rows, re.I):
            return None
        raise RuntimeError("Cannot confirm Docker GPU status. Video deferred.")
    candidates = []
    for row in rows.splitlines():
        fields = row.split(maxsplit=2)
        if len(fields)<2:
            continue
        cid, name = fields[:2]
        if name in ("claude-local-ninfer", "glimmer15", "gemma4-ninfer") or f":{LLM_HANDOFF_PORT}->" in row:
            candidates.append((cid,name))
    if not candidates:
        return None
    if len(candidates)!=1 or candidates[0][1] not in ("claude-local-ninfer", "glimmer15", "gemma4-ninfer"):
        raise RuntimeError("Multiple or unknown local model servers. Video deferred without pausing anything.")
    container = find_llm_container()
    private = _private(container or "")
    if not container or (private[1] if private else container) != candidates[0][0]:
        raise RuntimeError("Unsupported or changing model server. Reopen claude-local before generating video.")
    return container


def confirmed_paused(container):
    if private := _private(container):
        code,_ = _docker_run("exec",private[1],"/bin/sh","-c",
                             "test -e /dev/shm/studio.pause && test -e /dev/shm/studio.stopped", timeout=6)
        return code == 0
    code, status = _docker_run("inspect","--format","{{.State.Running}}",container,timeout=6)
    return code==0 and status=="false"


async def verify_video_scope():
    scope = _scope.get()
    if scope is None or not scope.video or not scope.active:
        raise RuntimeError("Managed video handoff required before submission.")
    worker = await asyncio.to_thread(video_target)
    if worker != (scope.target if scope.target and _private(scope.target) else None):
        raise RuntimeError("A local model appeared or changed during video handoff. Nothing submitted.")
    if scope.target and not await asyncio.to_thread(confirmed_paused, scope.target):
        raise RuntimeError("Local model pause is unconfirmed. Nothing submitted.")
    return "private" if scope.target and _private(scope.target) else "shared" if scope.target else "no model"


def _pause_target(container):
    private=_private(container)
    if private:
        return _docker_run("exec",private[1],"touch","/dev/shm/studio.pause")
    return _docker_run("stop","-t",str(STOP_GRACE),container,timeout=STOP_GRACE+60)


async def _resume_private(client,private):
    # The launcher owns the container lifetime. Never recreate a closed session.
    cid=private[1]
    ok,_=await asyncio.to_thread(_docker_run,"exec",cid,"/bin/sh","-c",
        "if test -e /dev/shm/studio.pause; then for i in $(seq 1 150); do test -e /dev/shm/studio.stopped && break; sleep .2; done; unlink /dev/shm/studio.pause; fi",timeout=45)
    if ok:
        return False
    deadline=time.monotonic()+LLM_HANDOFF_READY_TIMEOUT
    while time.monotonic()<deadline:
        try:
            reply=await client.get("http://127.0.0.1:"+private[2]+"/v1/models", timeout=3)
            if reply.status_code in (200,401,403): return True
        except httpx.HTTPError:
            pass
        if not await asyncio.to_thread(is_container_running,cid):return False
        await asyncio.sleep(1)
    return False


def gpu_status():
    """A supervised worker can release the GPU while its temporary container remains up."""
    code, raw = _docker_run("ps", "--format", "{{.Names}} {{.Ports}}", timeout=5)
    free = free_gpu_mb()
    names = [] if code else [line.split()[0] for line in raw.splitlines() if line.strip()]
    shared = [] if code else [line.split()[0] for line in raw.splitlines() if f":{LLM_HANDOFF_PORT}->" in line]
    private = [n for n in names if n.startswith("claude-local-ninfer")]
    mode = "docker-unavailable" if code else "shared" if shared else "private" if private else "offline"
    return dict(mode=mode, shared=shared, private=private, free_mib=free, memory_known=free is not None,
                handoff_supported=bool(find_llm_container()) if shared or private else False)


def is_container_running(container):
    if private:=_private(container):
        return _docker_run("exec",private[1],"test","!","-f","/dev/shm/studio.stopped")[0]==0
    code, out = _docker_run("inspect", "--format", "{{.State.Running}}", container)
    return code == 0 and out == "true"


def free_gpu_mb():
    code, out = _run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], 10)
    try:
        return int(out.splitlines()[0]) if code == 0 else None
    except (IndexError, ValueError):
        return None


def last_activity_line(container):
    """Latest log line stating how many requests are running, or None."""
    private=_private(container)
    code, out = _docker_run("logs", "--timestamps", "--tail", "60", private[1] if private else container)
    if code:
        return None
    return next((line for line in reversed(out.splitlines()) if _RUNNING.search(line)), None)


async def wait_until_idle(container, quiet, timeout):
    """Wait until the LLM has run no request for `quiet` seconds."""
    start = time.monotonic()
    seen, changed, busy_at = None, start, None
    while True:
        line = await asyncio.to_thread(last_activity_line, container)
        now = time.monotonic()
        if line != seen:
            seen, changed = line, now
        # A crashed or stopped logger must not look busy forever.
        if line and int(_RUNNING.search(line)[1]) > 0 and now - changed < LOG_TICK_STALE:
            busy_at = now
        if busy_at != now and now - (start if busy_at is None else busy_at) >= quiet:
            return
        if now - start >= timeout:
            raise RuntimeError(
                f"The local LLM is still answering another request after {int(timeout)} s, so it was not paused "
                "and nothing was generated. Try again when it is idle.")
        await asyncio.sleep(1)


async def is_llm_ready(client):
    base = f"http://127.0.0.1:{LLM_HANDOFF_PORT}"
    try:
        response = await client.get(base + "/health", timeout=5)
        if response.status_code == 200:
            return True
        # Servers without /health still answer the model list, possibly asking for a key.
        if response.status_code in (401, 404):
            return (await client.get(base + "/v1/models", timeout=5)).status_code in (200, 401)
    except httpx.HTTPError:
        pass
    return False


# ----------------------------------------------------------------------- #
#  State shared between server processes and the watchdog
# ----------------------------------------------------------------------- #

class FileLock:
    """Exclusive lock that the operating system releases when its process ends."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = None

    def try_acquire(self):
        if self._file is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            handle.close()
            return False
        self._file = handle
        return True

    def release(self):
        if self._file is None:
            return
        try:
            self._file.seek(0)
            msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._file.close()
            self._file = None


class StateFile:
    """Record of the container this feature stopped. Its modification time is the heartbeat."""

    def __init__(self, path):
        self.path = Path(path)

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def write(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")
        partial.write_text(json.dumps(state), encoding="utf-8")
        for attempt in range(20):   # replaced in one step, so a crash never leaves half a record
            try:
                os.replace(partial, self.path)
                return
            except PermissionError:   # briefly open in another process
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def touch(self):
        with contextlib.suppress(OSError):
            os.utime(self.path)

    def age(self):
        try:
            return time.time() - self.path.stat().st_mtime
        except OSError:
            return None

    def clear(self):
        for _ in range(20):
            try:
                self.path.unlink(missing_ok=True)
                return
            except PermissionError:   # briefly open in another process
                time.sleep(0.05)


# ----------------------------------------------------------------------- #
#  Giving the GPU back
# ----------------------------------------------------------------------- #

async def close_comfyui(comfy, abandon=False):
    """Close ComfyUI after its queue empties; unload its models if it is not ours to close."""
    deadline = time.monotonic() + (0 if abandon else QUEUE_WAIT)
    while time.monotonic() < deadline:
        try:
            queue = await comfy.get_queue_status()
        except Exception:
            break
        if not queue.get("queue_running") and not queue.get("queue_pending"):
            break
        await asyncio.sleep(2)
    comfy._cancel_idle_kill()
    if getattr(comfy,"protect_external",False) is True and comfy._comfyui_process is None:
        return
    if comfy._comfyui_process is None and comfy._adopted_pid is None:
        # Another process may have started it. Adopt it only if its identity can be verified.
        pid = await asyncio.to_thread(comfy._find_listening_pid)
        identity = await asyncio.to_thread(comfy._get_process_identity, pid) if pid else None
        if not identity:
            if pid:
                await comfy.free_memory()
            return
        comfy._adopted_pid, comfy._adopted_creation_time = pid, identity
    await comfy.kill_comfyui()


async def wait_for_pending_stop(container):
    """Let a stop finish that a dead process requested: the LLM still answers while it shuts down."""
    deadline = time.monotonic() + STOP_GRACE + 10
    while time.monotonic() < deadline and await asyncio.to_thread(is_container_running, container):
        await asyncio.sleep(1)


async def restart_llm(container):
    """Start the stopped container and wait until it answers. Returns True when it is ready."""
    async with httpx.AsyncClient(trust_env=False) as client:
        if private:=_private(container):
            return await _resume_private(client,private)
        for attempt in range(START_ATTEMPTS):
            if await is_llm_ready(client):
                return True   # started by hand, or a different model now serves the port
            if not await asyncio.to_thread(is_container_running, container):
                code, out = await asyncio.to_thread(_docker_run, "start", container, timeout=90)
                if code:
                    logger.error("LLM container did not start (attempt %d): %s", attempt + 1, out[-300:])
                    if "No such container" in out:
                        return False   # replaced by hand since; nothing left to restart
                    await asyncio.sleep(5)
                    continue
            deadline = time.monotonic() + LLM_HANDOFF_READY_TIMEOUT
            while time.monotonic() < deadline:
                if await is_llm_ready(client):
                    return True
                if not await asyncio.to_thread(is_container_running, container):
                    logger.error("LLM container exited while loading; starting it again")
                    break
                await asyncio.sleep(1)
    return False


async def wait_for_gpu_release():
    """LLM servers size their cache from free memory, so let ComfyUI's memory return first."""
    previous = None
    for _ in range(15):
        free = await asyncio.to_thread(free_gpu_mb)
        if free is None or (previous is not None and free <= previous + 200):
            return
        previous = free
        await asyncio.sleep(1)


async def give_back(comfy, container, abandon=False):
    try:
        await close_comfyui(comfy, abandon)
        await wait_for_gpu_release()
    except Exception as error:   # the LLM must return even if ComfyUI misbehaves
        logger.error("Closing ComfyUI before the LLM restart failed: %s", error)
    return await restart_llm(container)


# ----------------------------------------------------------------------- #
#  The handoff used by MCP tools
# ----------------------------------------------------------------------- #

class _Scope:
    def __init__(self, need_mb, background, video=False):
        self.video, self.target = video, None
        self.need_mb, self.background = need_mb, background
        self.active = False
        self.report = None
        self.pause_s = 0


RELEASE_ATTEMPTS = 30


class GpuHandoff:
    def __init__(self, comfy, directory=LLM_HANDOFF_DIR):
        self.comfy = comfy
        self.enabled = False   # switched on by the server entry point, never by an import
        self.lock = FileLock(Path(directory) / "handoff.lock")
        self.state_file = StateFile(Path(directory) / "state.json")
        self._gate = asyncio.Lock()
        self._users = 0
        self._exclusive_video = False
        self._state = None
        self._heartbeat = None
        self._stopping = None
        self._finishing = set()
        comfy.before_start = self.ensure

    # -- public API ------------------------------------------------------ #

    def tool(self, need):
        """Decorate a tool: the LLM pauses when ComfyUI is first needed and returns before the result does."""
        def decorate(function):
            signature = inspect.signature(function)

            @functools.wraps(function)
            async def wrapper(*args, **kwargs):
                if callable(need):
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    need_mb = need(bound.arguments)
                else:
                    need_mb = need
                async with self.scope(need_mb) as scope:
                    result = await function(*args, **kwargs)
                if scope is not None and scope.report and isinstance(result, list):
                    result = result + [TextContent(type="text", text=scope.report)]
                return result
            return wrapper
        return decorate

    @contextlib.asynccontextmanager
    async def scope(self, need_mb, background=False, *, video=False):
        """Everything inside shares one pause. Nested scopes reuse the outer one."""
        if video and (not self.enabled or _scope.get() is not None):
            raise RuntimeError("A dedicated video handoff is required.")
        if not self.enabled or _scope.get() is not None:
            yield None
            return
        scope = _Scope(need_mb, background, video)
        token = _scope.set(scope)
        abandoned = False
        try:
            yield scope
        except (asyncio.CancelledError, GeneratorExit):
            abandoned = True
            raise
        finally:
            _scope.reset(token)
            if scope.active:
                scope.active = False
                self._users -= 1
                # A separate task: cancelling the tool must not cancel the LLM restart.
                scope.report = await asyncio.shield(self._start_finishing(abandoned))

    async def ensure(self):
        """Called whenever ComfyUI is about to start. Does nothing outside a generation tool."""
        scope = _scope.get()
        if scope is None or scope.active:
            return
        async with self._gate:
            if self._exclusive_video or (scope.video and self._users):
                raise RuntimeError("GPU in use. An exclusive video cannot overlap another inference call.")
            try:
                if self._users == 0:
                    await self._take_lock()
                if self._state is None:
                    begin = time.monotonic()
                    await self._pause_llm(scope)
                    scope.pause_s = round(time.monotonic()-begin, 3)
            except BaseException:
                if self._users == 0:
                    self._start_finishing(abandoned=False)
                raise
            self._exclusive_video = scope.video
            if scope.video and self._state:
                scope.target = self._state["container"]
            self._users += 1
            scope.active = True

    # -- internals ------------------------------------------------------- #

    async def _take_lock(self):
        deadline = time.monotonic() + LLM_HANDOFF_LOCK_WAIT
        while not self.lock.try_acquire():
            if time.monotonic() >= deadline:
                raise RuntimeError("Another MCP session is still generating on this GPU. Try again when it finishes.")
            await asyncio.sleep(1)
        # A previous owner died and its watchdog has not acted yet: finish that handoff with this one.
        state, age = self.state_file.read(), self.state_file.age()
        if state is None:
            return
        if not _private(state["container"]) and ((age or 0)>3600 or await asyncio.to_thread(is_container_running, state["container"])):
            self.state_file.clear()
            return
        self._adopt(state)
        await asyncio.to_thread(start_watchdog, self.state_file.path, state["token"])

    async def _pause_llm(self, scope):
        container = await asyncio.to_thread(video_target if scope.video else find_llm_container)
        free = await asyncio.to_thread(free_gpu_mb)
        if free is None and scope.need_mb:
            raise RuntimeError("Unknown VRAM availability. Deferred before GPU submission.")
        if container is None:
            if free is not None and free < scope.need_mb:
                raise RuntimeError(f"Only {free} MiB available. No shared model can be paused. Check Docker and private instances.")
            return
        if not scope.video and free is not None and free >= scope.need_mb:
            return
        if scope.video:
            private = _private(container)
            code,_ = await asyncio.to_thread(_docker_run, "logs", "--tail", "1",
                                              private[1] if private else container, timeout=6)
            if code:
                raise RuntimeError("Cannot check if the local model is answering. Video deferred.")
        await wait_until_idle(container, BACKGROUND_QUIET if scope.background else FOREGROUND_QUIET,
                              BACKGROUND_BUSY_WAIT if scope.background else LLM_HANDOFF_BUSY_WAIT)
        state = {"token": uuid.uuid4().hex, "container": container, "stopped_at": time.time()}
        self.state_file.write(state)
        self._adopt(state)
        await asyncio.to_thread(start_watchdog, self.state_file.path, state["token"])
        logger.info("Pausing the local LLM: %s MB free, %d MB needed", free, scope.need_mb)
        # A separate task: a cancelled tool cannot interrupt docker, so _finish() must wait for it.
        self._stopping = asyncio.create_task(asyncio.to_thread(_pause_target,container))
        code, out = await asyncio.shield(self._stopping)
        if code:
            raise RuntimeError(f"The local LLM could not be paused, so nothing was generated: {out[-300:]}")
        self.state_file.write({**state, "stopped": True})
        for _ in range(RELEASE_ATTEMPTS):   # the driver returns memory shortly after the process exits
            free = await asyncio.to_thread(free_gpu_mb)
            if free is not None and free >= scope.need_mb:
                if not scope.video or await asyncio.to_thread(confirmed_paused, container):
                    return
            await asyncio.sleep(1)
        raise RuntimeError(f"Insufficient VRAM after pause ({free} MiB available). No job submitted.")

    def _adopt(self, state):
        self._state = state
        if self._heartbeat is None:
            self._heartbeat = asyncio.create_task(self._beat())

    async def _beat(self):
        while True:
            self.state_file.touch()
            await asyncio.sleep(HEARTBEAT)

    def _start_finishing(self, abandoned):
        task = asyncio.create_task(self._finish(abandoned))
        self._finishing.add(task)
        task.add_done_callback(self._finishing.discard)
        return task

    async def _finish(self, abandoned):
        """Return the GPU once the last user is done. Returns a note for the tool result."""
        async with self._gate:
            if self._users:
                return None   # another tool call still needs the GPU
            state, note = self._state, None
            try:
                if self._stopping is not None:
                    await self._stopping
                if state is not None:
                    ready = await give_back(self.comfy, state["container"], abandoned)
                    paused = int(time.time() - state["stopped_at"])
                    if ready:
                        self.state_file.clear()
                        note = f"The local LLM was paused for {paused} s to free the GPU and is running again."
                        logger.info(note)
                    else:
                        # The state file stays, so the watchdog keeps trying once the lock is free.
                        note = "The local LLM was paused for this job and has not restarted yet. Check its container."
                        logger.error(note)
            finally:
                self._exclusive_video = False
                self._state = self._stopping = None
                if self._heartbeat is not None:
                    self._heartbeat.cancel()
                    self._heartbeat = None
                self.lock.release()
            return note


# ----------------------------------------------------------------------- #
#  Watchdog process
# ----------------------------------------------------------------------- #

def start_watchdog(state_path, token):
    """Start the watchdog through a short-lived parent, so closing the MCP process tree cannot reach it."""
    command = [sys.executable, str(Path(__file__).resolve()), "launch", str(state_path), token]
    code, out = _run(command, 30)
    if code:
        raise RuntimeError(f"The LLM restart watchdog did not start, so the LLM was left running: {out[-300:]}")


def _launch_detached(state_path, token):
    command = [sys.executable, str(Path(__file__).resolve()), "watch", state_path, token]
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    options = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   cwd=str(Path(__file__).resolve().parent))
    try:
        subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **options)
    except OSError:   # the client's job object forbids breaking away
        subprocess.Popen(command, creationflags=flags, **options)


async def watch(state_path, token, poll=3.0):
    """Restart the LLM if the process that stopped it dies or hangs."""
    from comfy_client import ComfyUIClient

    state_file = StateFile(state_path)
    lock = FileLock(Path(state_path).with_name("handoff.lock"))
    while True:
        state = state_file.read()
        if state is None and state_file.age() is not None:
            await asyncio.sleep(poll)   # present but briefly unreadable
            continue
        if state is None or state.get("token") != token:
            return "finished"
        owned = lock.try_acquire()
        if owned or (state_file.age() or 0) > HEARTBEAT_STALE:
            try:
                state = state_file.read()   # the owner may have finished just before releasing the lock
                if state is None or state.get("token") != token:
                    return "finished"
                logger.warning("The MCP server stopped before restarting the LLM; restarting it now")
                if not state.get("stopped"):
                    await wait_for_pending_stop(state["container"])
                comfy = ComfyUIClient()
                comfy.protect_external=True
                try:
                    ready = await give_back(comfy, state["container"])
                finally:
                    await comfy.close()
                state_file.clear()
                logger.warning("LLM restart %s", "succeeded" if ready else "FAILED")
                return "restored" if ready else "failed"
            finally:
                lock.release()
        await asyncio.sleep(poll)


def main(argv):
    if len(argv) != 3 or argv[0] not in ("launch", "watch"):
        print("Internal helper of the MCP server: launch|watch <state file> <token>")
        return 2
    mode, state_path, token = argv
    if mode == "launch":
        _launch_detached(state_path, token)
        return 0
    log = logging.handlers.RotatingFileHandler(Path(state_path).with_name("watchdog.log"),
                                               maxBytes=200_000, backupCount=1, encoding="utf-8")
    log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(log)
    try:
        asyncio.run(watch(state_path, token))
    except Exception:
        logger.exception("Watchdog failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
