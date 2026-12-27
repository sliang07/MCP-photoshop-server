from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import critique as c
import pixal3d_server as p
import json

if __name__ == "__main__":
    rev, review = sys.argv[1:3]
    for local, avail, quality, failed, expected in [
        (False, True, "routine", [], "local"),
        (True, True, "final", [], "local"),
        (False, False, "final", [], "local"),
        (False, True, "routine", ["a", "b"], "ask_opus"),
        (False, True, "routine", ["a", "a"], "local"),
    ]:
        assert c.route(quality, failed, avail, local, "ordinary")["destination"] == expected
    r = c.prepare(p.run_blender, rev, review, "final", [], True, False, "visual", "Feet below origin")
    assert r["request"]["effort"] == "high"
    assert (
        c.prepare(p.run_blender, rev, review, "final", [], True, False, "visual", "Repeat")["destination"]
        == "local"
    )
    tested = c.correct(p.run_blender, review, "ground", "Feet below origin")
    report = json.loads(tested[0].text)
    print(report)
    assert report["improved"] and report["protected_equal"]
    try:
        c.correct(p.run_blender, review, "ground", "Feet below origin")
    except FileExistsError:
        print("Duplicate suppressed")
    else:
        raise AssertionError("duplicate correction")
