"""Claude Code PreToolUse check for accidental raw video submissions. No input logging."""

import json, os, re, sys
from pathlib import Path

REASON = (
    "Use the Pixal3D MCP video tools so Studio can reserve the GPU and verify the file. "
    "Direct ComfyUI video submissions, including background scripts, are blocked. "
    "If a required option is unavailable, explain it and stop before generating. "
    "For a previous attempt inspect the queue and video_job. Do not resubmit."
)
VIDEO = re.compile(r"MiniMaxH3(?:Reference|Image|Text)ToVideo|SaveVideo|CreateVideo|VHS_VideoCombine", re.I)
SUBMIT = re.compile(r"""/prompt\b|\b(?:queue_prompt|submit_workflow|queuePrompt)\b""", re.I)
ACTION = re.compile(
    r"""(?:\bpost\b|urlopen|urllib|Invoke-(?:WebRequest|RestMethod)|requests\.|httpx|curl\b|fetch\s*\(|\b(?:queue_prompt|submit_workflow|queuePrompt)\b)""",
    re.I,
)
SCRIPT = re.compile(
    r"""(?i)(?:"([^"\r\n]+\.(?:pyw?|ps1|cmd|bat|[cm]?js|sh))"|'([^'\r\n]+\.(?:pyw?|ps1|cmd|bat|[cm]?js|sh))'|([^\s;&|"'<>]+\.(?:pyw?|ps1|cmd|bat|[cm]?js|sh))(?=$|[\s;&|]))"""
)


def direct(text):
    if not SUBMIT.search(text) or not ACTION.search(text):
        return False
    if VIDEO.search(text):
        return True
    # Do not mistake queue snapshots, documentation or normal file operations for POSTs.
    return bool(
        re.search(r"""(?:localhost|127\.0\.0\.1|\[::1\]|:8188|comfyui)""", text, re.I)
        and re.search(
            r"""(?i)(?:\bpost\b|--data\b|\s-d\s|--json\b|urlopen\([^)]*\bdata|queue_prompt|queuePrompt)""",
            text,
        )
    )


def gpu_reserved(path):
    import msvcrt

    try:
        with path.open("r+b") as handle:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def check(event):
    if event.get("hook_event_name") == "UserPromptSubmit":
        if gpu_reserved(Path(__file__).resolve().parent / ".handoff" / "handoff.lock"):
            return {
                "decision": "block",
                "reason": "Studio is using the GPU. Wait for the local model to return before sending another prompt.",
            }
        return {}
    if event.get("hook_event_name") != "PreToolUse":
        return {}
    inp = event.get("tool_input", {})
    command = inp.get("command") or inp.get("code") or ""
    if not isinstance(command, str):
        return {}
    blocked = direct(command)
    if not blocked and re.search(
        r"(?i)\b(?:python[\d.]*|py|node|powershell|pwsh|cmd|bash|sh|wsl)(?:\.exe)?\b|^\s*[.&]", command
    ):
        cwd = Path(event.get("cwd") or os.getcwd())
        for match in list(SCRIPT.finditer(command))[:12]:
            name = next(v for v in match.groups() if v)
            name = re.sub(r"^/([a-zA-Z])/", r"\1:/", name)
            if name.startswith(("\\\\", "//")):
                continue
            try:
                p = cwd / Path(os.path.expandvars(name)).expanduser()
                if (
                    p.is_file()
                    and p.stat().st_size <= 2097152
                    and direct(p.read_text("utf-8-sig", errors="ignore"))
                ):
                    blocked = True
                    break
            except (OSError, ValueError, RuntimeError):
                continue
    if blocked:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": REASON,
            }
        }
    return {}


def settings(config):
    from copy import deepcopy

    out = deepcopy(config)
    command = f'"{Path(sys.executable).as_posix()}" -I -B "{Path(__file__).resolve().as_posix()}"'
    handlers = out.setdefault("hooks", {}).setdefault("PreToolUse", [])
    entry = {
        "matcher": "^(Bash|PowerShell|Powershell|mcp__blender__execute_blender_code)$",
        "hooks": [{"type": "command", "command": command, "timeout": 6}],
    }
    prompts = out["hooks"].setdefault("UserPromptSubmit", [])
    prompt_check = {"hooks": entry["hooks"]}
    if prompt_check not in prompts:
        prompts.append(prompt_check)
    if entry not in handlers:
        handlers.append(entry)
    return out


if __name__ == "__main__":
    print(json.dumps(check(json.load(sys.stdin))))
