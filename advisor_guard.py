"""Claude Code hook for explicit local-only instructions in Glimmer sessions.
Keep a session flag and minimal review counts. Never log prompts, files or answers.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

PRIVATE = re.compile(
    r"\b(?:local[ -]only|offline[ -]only|keep (?:it|this|everything|all(?: of)? (?:it|this)) "
    r"(?:strictly )?local|(?:stay|work|run|process)(?: entirely| strictly)? (?:local|offline)|"
    r"(?:no|without|declined?) (?:any )?(?:external (?:reviews?|calls?|services?)|opus|cloud)|"
    r"(?:never|don['’]?t|do not|cannot) (?:allow|use|call|ask|consult|invoke|contact) (?:the )?(?:opus|cloud|advisor)|"
    r"(?:never|don['’]?t|do not) (?:upload|send|share) (?:this|anything|my|the|these|files?|images?|data))\b",
    re.I,
)
ALLOW = re.compile(
    r"^\s*(?:please\s+)?(?:allow (?:opus|external reviews?)|(?:opus|external reviews?) (?:is |are )?(?:allowed|permitted)|"
    r"disable local[ -]only mode)\b",
    re.I,
)
TOOL = "mcp__opus-advisor__ask_opus"


def guard(event, root):
    name = event["hook_event_name"]
    session = hashlib.sha256(event["session_id"].encode()).hexdigest()
    flag = root / "privacy" / session
    if name == "UserPromptSubmit":
        prompt = event.get("prompt", "")
        if PRIVATE.search(ALLOW.sub("", prompt)):
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
        elif ALLOW.search(prompt):
            flag.unlink(missing_ok=True)
        if flag.exists():
            return {
                "hookSpecificOutput": {
                    "hookEventName": name,
                    "additionalContext": "Local only for this session. Do not consult external reviewers. Continue locally.",
                }
            }
    elif event.get("tool_name") == TOOL:
        if name == "PreToolUse" and flag.exists():
            return {
                "hookSpecificOutput": {
                    "hookEventName": name,
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "Local-only request. Continue locally. Do not retry.",
                }
            }
        if name in ("PostToolUse", "PostToolUseFailure"):
            log = root / "advisor"
            log.mkdir(parents=True, exist_ok=True)
            effort = event.get("tool_input", {}).get("effort", "medium")
            if effort not in ("low", "medium", "high", "xhigh"):
                effort = "unspecified"
            (log / (uuid.uuid4().hex + ".json")).write_text(
                json.dumps(dict(at=time.time(), effort=effort, completed=name == "PostToolUse")),
                encoding="utf-8",
            )
    return {}


def settings(existing):
    import copy

    out = copy.deepcopy(existing)
    command = f'"{Path(sys.executable).as_posix()}" -I -B "{Path(__file__).resolve().as_posix()}"'
    for name in ("UserPromptSubmit", "PreToolUse", "PostToolUse", "PostToolUseFailure"):
        handlers = out.setdefault("hooks", {}).setdefault(name, [])
        entry = {"hooks": [{"type": "command", "command": command, "timeout": 5}]}
        if name != "UserPromptSubmit":
            entry["matcher"] = "^" + TOOL + "$"
        if entry not in handlers:
            handlers.append(entry)
    return out


if __name__ == "__main__":
    event = json.load(sys.stdin)
    root = Path(os.getenv("CREATIVE_ROOT", Path.home() / "Documents" / "Glimmer Studio"))
    print(json.dumps(guard(event, root)))
