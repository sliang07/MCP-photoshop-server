"""Single-use graph checks for Studio-started ComfyUI servers. Standalone ComfyUI stays independent."""

import contextlib, hashlib, json, logging, os, re, time, uuid
from pathlib import Path

NODE_CLASS_MAPPINGS = {}
DIRECTORY = Path(__file__).resolve().parent / ".handoff" / "video-permits"


def video(graph):
    return (
        isinstance(graph, dict)
        and any(
            isinstance(n, dict) and re.fullmatch(r"MiniMaxH3.*ToVideo", str(n.get("class_type", "")))
            for n in graph.values()
        )
        and any(
            isinstance(n, dict) and n.get("class_type") in ("SaveVideo", "CreateVideo", "VHS_VideoCombine")
            for n in graph.values()
        )
    )


def fingerprint(payload):
    data = json.dumps([payload.get("client_id"), payload.get("prompt")], sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


@contextlib.contextmanager
def permit(payload, directory=DIRECTORY):
    if not video(payload["prompt"]):
        yield
        return
    directory.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    path = directory / token
    with path.open("x", encoding="ascii") as f:
        f.write(fingerprint(payload))
    payload["studio_permit"] = token
    try:
        yield
    finally:
        payload.pop("studio_permit", None)
        path.unlink(missing_ok=True)


def gate(payload, directory):
    if not video(payload.get("prompt")):
        return payload
    token = payload.pop("studio_permit", None)
    if isinstance(token, str) and re.fullmatch(r"[a-f0-9]{32}", token):
        path = directory / token
        try:
            if (
                -2 <= time.time() - path.stat().st_mtime < 90
                and not path.is_symlink()
                and path.read_text("ascii") == fingerprint(payload)
            ):
                path.unlink()
                return payload
        except (OSError, ValueError, TypeError):
            pass
    logging.warning("Studio blocked a direct H3 video submission. Use generate_video.")
    # ComfyUI ignores exceptions in prompt handlers. Return a missing prompt, which it rejects before queuing.
    return {}


def register():
    from server import PromptServer

    directory = Path(os.environ["GLIMMER_VIDEO_PERMITS"])
    PromptServer.instance.add_on_prompt_handler(lambda payload: gate(payload, directory))


if os.getenv("GLIMMER_VIDEO_PERMITS") and Path(__file__).name == "__init__.py":
    register()
