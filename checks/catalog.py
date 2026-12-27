"""Seed the example catalog with generated demo props. Only touches new revisions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asset_library as library
import studio
import asset_core as core
import pixal3d_server as p


def check(root):
    generated = studio.read(root / "test-library/anvil-run.json")
    anvil = generated[1]
    axe = studio.read(root / "experiment/smooth3.json")
    samples = [
        (
            "anvil",
            "Forged iron anvil",
            anvil["glb_path"],
            generated[-1]["selected"],
            "Dark weathered iron, flared feet and a long horn",
        ),
        (
            "axe",
            "Rune axe",
            axe["glb_path"],
            studio.read(Path(axe["recipe"]))["source"],
            "Wolf carving, runes and a leather grip",
        ),
        (
            "hammer",
            "Copper-faced hammer",
            str(root / "experiment/hammer.blend"),
            "",
            "Straight ash handle and asymmetric peen",
        ),
    ]
    ids = {}
    for slug, title, path, reference, note in samples:
        existing = library.search(slug, "workshop demo")
        if existing:
            ids[slug] = existing[0]["revision"]
            continue
        entry = studio.save_revision(p.run_blender, path, reference=reference, target="*", note=title)
        ids[slug] = entry["revision"]
        info = library.describe(p.run_blender, ids[slug], title, "workshop demo", ["blacksmith", slug], note)
        print(title, info["dimensions_m"], ids[slug], flush=True)
    core.atomic(root / "sample-ids.json", ids)
    library.rebuild()
    found = library.search("weathered anvil with a horn", "workshop demo")[0]
    assert found["revision"] == ids["anvil"]
    recipe = library.recipe(found["revision"])
    assert recipe["image"]["seed"] == 2417 and recipe["image_to_3d"]["seed"] == 2417
    assert core.digest(recipe["image_to_3d"]["image_path"]) == recipe["original_settings"]["source_hash"]
    print("Recovered image and reconstruction recipes", flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
