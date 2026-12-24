import unittest
from unittest.mock import patch

from PIL import Image

import canvas as canvas_module
from canvas import BLEND_MODES, Canvas


def solid(color, size=(8, 6)):
    return Image.new("RGBA", size, color)


def document(canvas):
    return (canvas.width, canvas.height, canvas.active_layer_index,
            [layer.to_dict() for layer in canvas.layers])


def edited_canvas():
    """A document after pixel, mask, settings, duplicate and merge steps, with each step's expected state."""
    canvas = Canvas(8, 6, (10, 20, 30))
    expected = [document(canvas)]

    def step(change):
        change()
        expected.append(document(canvas))

    def mask_active():
        canvas.layers[canvas.active_layer_index].mask = Image.linear_gradient("L").resize((8, 6))
        canvas._save_state()

    step(lambda: canvas.add_layer("a", solid((200, 0, 0, 128)), 0.6, "overlay"))
    step(mask_active)
    step(lambda: canvas.rename_layer("renamed"))
    step(lambda: canvas.duplicate_layer())
    step(lambda: canvas.translate_layer(2, 1))
    step(lambda: canvas.set_layer_opacity(opacity=0.25))
    step(lambda: canvas.add_layer("b", solid((0, 90, 250, 255))))
    step(lambda: canvas.reorder_layer(canvas.active_layer_index, "down"))
    return canvas, expected


class UndoHistoryTests(unittest.TestCase):
    def check_every_step(self, canvas, expected):
        for state in reversed(expected[:-1]):
            self.assertTrue(canvas.undo())
            self.assertEqual(document(canvas), state)
        self.assertFalse(canvas.undo())
        for state in expected[1:]:
            self.assertTrue(canvas.redo())
            self.assertEqual(document(canvas), state)
        self.assertFalse(canvas.redo())

    def test_every_step_is_restored_exactly(self):
        self.check_every_step(*edited_canvas())

    def test_every_step_is_restored_exactly_when_old_pixels_are_packed(self):
        with patch.object(canvas_module, "MAX_UNDO_MEMORY_MB", 0):
            canvas, expected = edited_canvas()
            current = canvas._history_pixels(canvas.undo_stack[-1:])
            older = [p for p in canvas._history_pixels(canvas.undo_stack) if p not in current]
            self.assertTrue(older)
            self.assertTrue(all(p.image is None and p.png for p in older))
            self.assertTrue(all(p.image is not None for p in current))
            self.check_every_step(canvas, expected)

    def test_unchanged_pixels_are_shared_between_steps(self):
        canvas = Canvas(8, 6)
        canvas.add_layer("top", solid((1, 2, 3, 255)))
        canvas.rename_layer("x")
        canvas.layers[1].image = solid((9, 9, 9, 255))
        canvas._save_state()
        added, renamed, painted = canvas.undo_stack[-3:]
        self.assertIs(renamed["layers"][1]["image"], added["layers"][1]["image"])
        self.assertIsNot(painted["layers"][1]["image"], renamed["layers"][1]["image"])
        self.assertIs(painted["layers"][0]["image"], added["layers"][0]["image"])
        canvas.undo()
        canvas.rename_layer("after undo")
        self.assertIs(canvas.undo_stack[-1]["layers"][1]["image"], added["layers"][1]["image"])

    def test_in_place_edit_is_recorded_and_leaves_earlier_steps_alone(self):
        canvas = Canvas(8, 6)
        original = document(canvas)
        canvas.layers[0].image.putpixel((3, 2), (1, 2, 3, 4))
        canvas.rename_layer("poked")
        poked = document(canvas)
        canvas.undo()
        self.assertEqual(document(canvas), original)
        canvas.redo()
        self.assertEqual(document(canvas), poked)


class FastBlendTests(unittest.TestCase):
    def test_every_value_pair_matches_the_per_pixel_formula(self):
        """All 65536 bottom/top pairs, with alpha varying along the top values."""
        across = Image.linear_gradient("L").transpose(Image.Transpose.ROTATE_90)
        down = Image.linear_gradient("L")
        alpha = Image.radial_gradient("L")
        bottom = Image.merge("RGBA", (down, across, down, Image.new("L", (256, 256), 255)))
        top = Image.merge("RGBA", (across, down, across, alpha))
        for mode in ("overlay", "color_dodge", "color_burn", "hard_light", "soft_light", "exclusion"):
            formula = getattr(canvas_module, f"_{mode}")
            result = BLEND_MODES[mode](bottom, top)
            for channel in range(3):
                expected = [int(b + (formula(b, t) - b) * a / 255) for b, t, a in
                            zip(bottom.getdata(channel), top.getdata(channel), alpha.getdata())]
                self.assertEqual(list(result.getdata(channel)), expected, f"{mode} channel {channel}")


if __name__ == "__main__":
    unittest.main()
