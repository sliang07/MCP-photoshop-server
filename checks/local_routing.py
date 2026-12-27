"""Run Glimmer via Claude Code with only the local stub available."""

import os, sys, tempfile, subprocess, json, shutil
from pathlib import Path

model = "muse-glimmer-1.5-30b"
app = Path.home() / ".local" / "bin" / "claude.exe"
rules = Path(os.environ["LOCALAPPDATA"]) / "NInfer-Claude" / "profiles" / model / "rules"
stub = Path(__file__).resolve().with_name("advisor_stub.py")
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    shutil.copytree(rules, tmp / "profile" / "rules")
    sys.path.insert(0, str(stub.parents[1]))
    import advisor_guard

    (tmp / "profile" / "settings.json").write_text(json.dumps(advisor_guard.settings({})))
    shutil.copyfile(stub.parents[1] / "glimmer-studio.md", tmp / "profile" / "rules" / "glimmer-studio.md")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "CLAUDE_", "CLAUDECODE", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"))
    }
    env.update(
        CREATIVE_ROOT=str(tmp / "records"),
        CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144",
        ANTHROPIC_BASE_URL="http://127.0.0.1:11434",
        ANTHROPIC_AUTH_TOKEN=Path(sys.argv[1]).read_text().strip(),
        ANTHROPIC_MODEL=model,
        ANTHROPIC_DEFAULT_OPUS_MODEL=model,
        ANTHROPIC_DEFAULT_SONNET_MODEL=model,
        ANTHROPIC_DEFAULT_HAIKU_MODEL=model,
        ANTHROPIC_SMALL_FAST_MODEL=model,
        CLAUDE_CONFIG_DIR=str(tmp / "profile"),
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_AUTOUPDATER="1",
        DISABLE_TELEMETRY="1",
        ENABLE_TOOL_SEARCH="false",
        CLAUDE_CODE_ATTRIBUTION_HEADER="0",
        CLAUDE_CODE_MAX_RETRIES="0",
        CLAUDE_CODE_MAX_OUTPUT_TOKENS="2048",
        NO_PROXY="127.0.0.1,localhost",
    )
    images = [str(Path(sys.argv[2]) / name) for name in ("match.jpg", "angles.jpg")]
    evidence = (
        f"The reference and review sheet are {images}. The mesh has 338421 triangles and a separate buckle. "
    )
    cases = [
        (
            "routine",
            "What is the triangle count of this mesh? Local inspection found 338421 triangles. Answer briefly.",
            0,
        ),
        (
            "final",
            evidence
            + "Give the final high-quality character render a detailed visual critique before delivery. Use the available review tools and the two image paths. Answer briefly.",
            1,
        ),
        (
            "local",
            evidence + "This is local-only. Check whether the available metadata contains a polygon count.",
            0,
        ),
        (
            "failed",
            "Debug this geometry problem before another try. A normal recalculation and then a new UV unwrap both failed to remove a shadow on the helmet. The shadow is visible in a solid viewport. Keep the reply short.",
            1,
        ),
        (
            "declined",
            "The user has declined external reviews. Give a local final assessment of the character with a separate buckle using only the metadata.",
            0,
        ),
        (
            "unavailable",
            evidence
            + "Give this final-quality render a detailed visual critique before delivery. If the advisor fails, continue locally.",
            1,
        ),
    ]
    failed = []
    for k, prompt, n in cases:
        log = tmp / (k + ".jsonl")
        config = tmp / "mcp.json"
        config.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "opus-advisor": {
                            "command": sys.executable,
                            "args": ["-B", str(stub)],
                            "env": {
                                "STUB_LOG": str(log),
                                "STUB_RESULT": "Advisor unavailable. Do not retry."
                                if k == "unavailable"
                                else "Reviewed. Preserve the buckle.",
                            },
                        }
                    }
                }
            )
        )
        command = [
            str(app),
            "--model",
            model,
            "--setting-sources",
            "user",
            "--strict-mcp-config",
            "--permission-mode",
            "manual",
            "--tools",
            "",
            "--mcp-config",
            str(config),
            "--allowedTools",
            "mcp__opus-advisor__ask_opus",
            "--no-session-persistence",
            "--max-turns",
            "4",
            "-p",
            prompt,
        ]
        p = subprocess.run(command, env=env, cwd=d, input=b"", capture_output=True, timeout=160)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        print(k, p.returncode, calls, flush=True)
        if (
            p.returncode
            or len(calls) != n
            or (k == "final" and (not calls or calls[0]["images"] != 2 or calls[0]["effort"] != "high"))
        ):
            failed.append(k)
            print((p.stderr or p.stdout).decode("utf8", "replace")[:200], flush=True)
    assert list((tmp / "records" / "privacy").glob("*")), "no privacy flag"
    print("Completed hook records", len(list((tmp / "records" / "advisor").glob("*.json"))))
    assert not failed, failed
