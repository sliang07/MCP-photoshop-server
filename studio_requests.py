"""Explicit staging for expensive work. The browser can approve but cannot run tools."""

import inspect
import time
import studio as s
import asset_core as core


def request_path(key):
    return s.folder("approvals", key)


def status(key):
    d = request_path(key)
    result = s.read(d / "request.json")
    state = "pending"
    if (d / "decision.json").is_file():
        state = s.read(d / "decision.json")["decision"]
    if (d / "consumed").exists():
        state = "consumed"
    if (d / "result.json").exists():
        state = s.read(d / "result.json")["state"]
    return {k: result[k] for k in ("key", "tool", "label", "created", "summary")} | {"state": state}


def decide(key, decision):
    if decision not in ("approved", "declined") or status(key)["state"] != "pending":
        raise ValueError("Request is no longer awaiting approval")
    import json

    with (request_path(key) / "decision.json").open("x", encoding="utf-8") as file:
        json.dump(dict(decision=decision), file)
    return status(key)


def fingerprint(args):
    paths = [args.get("image_path")] + list((args.get("extra_views") or {}).values())
    return {p: core.digest(core.local(p, s.IMAGES)) for p in paths if p}


def stage(tool, label, arguments, handler):
    if not label.strip():
        raise ValueError("Provide a short public label without private details")
    bound = inspect.signature(handler).bind(**arguments)
    bound.apply_defaults()
    a = bound.arguments
    summary = {
        k: a[k]
        for k in ("model", "quality", "candidates", "save_blend", "allow_automatic_selection")
        if k in a
    }
    summary["views"] = 1 + len(a.get("extra_views") or {})
    key = s.uid()
    core.atomic(
        request_path(key) / "request.json",
        dict(
            key=key,
            label=label[:90],
            tool=tool,
            summary=summary,
            arguments=arguments,
            created=time.time(),
            hashes=fingerprint(a),
        ),
    )
    return status(key)


async def execute(key, tools):
    if status(key)["state"] != "approved":
        raise PermissionError("Wait for approval in the local dashboard")
    d = request_path(key)
    data = s.read(d / "request.json")
    handler = tools[data["tool"]]
    if fingerprint(data["arguments"]) != data["hashes"]:
        raise ValueError("Source changed. Stage a new request")
    with (d / "consumed").open("x"):
        pass
    try:
        answer = await handler(**data["arguments"])
    except BaseException:
        core.atomic(d / "result.json", dict(state="check"))
        raise
    core.atomic(d / "result.json", dict(state="completed"))
    return answer


def register(app, convert, batch):
    from typing import Literal
    from mcp.types import TextContent
    import json

    @app.tool()
    async def studio_approval(
        action: Literal["stage", "status", "execute"],
        key: str = "",
        label: str = "",
        tool: Literal["image_to_3d", "concept_to_draft"] = "image_to_3d",
        arguments: dict | None = None,
    ):
        """Optional user approval before expensive work. Stage exact generation arguments and a nonprivate label. Only the dashboard can approve. Execute exactly once with the returned key."""
        tools = {"image_to_3d": convert, "concept_to_draft": batch}
        if action == "execute":
            return await execute(key, tools)
        if action == "stage":
            fn = tools[tool]
            data = stage(tool, label, arguments or {}, fn)
        else:
            data = status(key)
        return [TextContent(type="text", text=json.dumps(data))]
