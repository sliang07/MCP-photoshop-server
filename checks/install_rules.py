"""Install versioned Glimmer instructions and session hooks, preserving other user settings."""

import json, shutil, sys, time
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
import advisor_guard, video_guard


def install(profiles):
    for name in ("muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-uncensored"):
        profile = profiles / name
        assert (profile / "rules" / "opus-advisor.md").is_file()
        config = profile / "settings.json"
        target = profile / "rules" / "glimmer-studio.md"
        prev = json.loads(config.read_text("utf-8-sig")) if config.exists() else {}
        settings = video_guard.settings(advisor_guard.settings(prev))
        stamp = str(time.time_ns())
        for p in [config, target]:
            if p.exists():
                b = profile / "backups" / ("studio-" + stamp) / p.name
                b.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(p, b)
        if prev != settings:
            # Keep existing file attributes on encrypted user profiles.
            original = config.read_bytes() if config.exists() else None
            try:
                config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
                assert json.loads(config.read_text("utf-8")) == settings
            except BaseException:
                if original is not None:
                    config.write_bytes(original)
                raise
        shutil.copyfile(base / target.name, target)
        assert json.loads(config.read_text("utf-8-sig")) == settings
        print(profile.name, stamp)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
