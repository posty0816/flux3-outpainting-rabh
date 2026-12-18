"""Canvas geometry and one-call generation without a model or GPU."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import app_rabh as app


class AppTest(unittest.TestCase):
    def test_canvas(self):
        cases = [
            ((384, 512), (0, 0, 16, 0), (400, 512)),
            ((384, 512), (0, 0, 128, 0), (512, 512)),
            ((384, 512), (128, 0, 0, 0), (512, 512)),
            ((512, 384), (0, 128, 0, 0), (512, 512)),
            ((512, 384), (0, 0, 0, 128), (512, 512)),
            ((384, 384), (64, 64, 64, 64), (512, 512)),
            ((512, 512), (0, 0, 256, 0), (768, 512)),
            ((480, 640), (0, 0, 128, 0), (608, 640)),
            ((384, 512), (0, 0, 10, 0), (394, 512)),
            ((385, 511), (16, 0, 0, 0), (401, 511)),
            ((385, 511), (0, 0, 16, 0), (401, 511)),
            ((385, 511), (0, 16, 0, 0), (385, 527)),
            ((385, 512), (0, 0, 0, 16), (385, 528)),
            ((385, 511), (3, 7, 11, 19), (399, 537)),
        ]
        for size, pads, expected in cases:
            with self.subTest(size=size, pads=pads):
                shape = (size[1], size[0], 3)
                rgb = np.random.default_rng(5).integers(0, 256, shape, dtype=np.uint8)
                canvas, mask, meta = app.preview(Image.fromarray(rgb), *pads, False)
                self.assertEqual(canvas.size, expected)
                self.assertEqual(mask.size, expected)
                self.assertEqual(meta["canvas_size"], list(expected))
                self.assertEqual(meta["actual_padding"], dict(zip(("left", "top", "right", "bottom"), pads)))
                self.assertEqual(meta["keep_bbox"], [pads[0], pads[1], pads[0] + size[0], pads[1] + size[1]])
                self.assertFalse(meta["resized"])
                x0, y0, x1, y1 = meta["keep_bbox"]
                np.testing.assert_array_equal(np.asarray(canvas)[y0:y1, x0:x1], rgb)
                keep = np.zeros((expected[1], expected[0]), bool)
                keep[y0:y1, x0:x1] = True
                np.testing.assert_array_equal(np.asarray(mask) == 0, keep)
                self.assertTrue(np.all(np.asarray(canvas)[~keep] == 128))

    def test_invalid(self):
        for size, pads in [
            ((384, 512), (0, 0, 0, 0)),
            ((384, 512), (-1, 0, 16, 0)),
            ((1728, 2304), (0, 0, 128, 0)),
            # The visible 650 x 601 fits the area budget, the aligned 656 x 608 does not.
            ((649, 601), (1, 0, 0, 0)),
        ]:
            with self.subTest(size=size, pads=pads), self.assertRaises(ValueError):
                app.prepare_canvas(Image.new("RGB", size), *pads, False)

    def test_resize(self):
        image = Image.new("RGB", (1728, 2304), (3, 4, 5))
        canvas, mask, meta = app.prepare_canvas(image, 0, 0, 128, 0, True)
        self.assertEqual(canvas.size, (608, 640))
        self.assertEqual(meta["retained_image_size"], [480, 640])
        self.assertTrue(meta["resized"])
        self.assertTrue(np.all(np.asarray(canvas)[np.asarray(mask) == 0] == [3, 4, 5]))

    def test_resize_keeps_unaligned_height(self):
        image = Image.new("RGB", (1000, 733))
        canvas, _, meta = app.prepare_canvas(image, 0, 0, 128, 0, True)
        self.assertEqual(meta["retained_image_size"], [640, 469])
        self.assertEqual(canvas.size, (768, 469))
        self.assertEqual(meta["model_canvas_size"], [768, 480])
        self.assertEqual(meta["keep_bbox"], [0, 0, 640, 469])

    def test_unaligned_generation(self):
        rng = np.random.default_rng(7)
        image = Image.fromarray(rng.integers(0, 256, (79, 65, 3), dtype=np.uint8))
        cases = [
            # Requested margins, model dimensions, offset of the visible crop.
            ((17, 0, 0, 0), (96, 80), (14, 0)),
            ((0, 0, 10, 0), (80, 80), (0, 0)),
            ((0, 6, 0, 0), (80, 96), (0, 11)),
            ((0, 0, 0, 3), (80, 96), (0, 0)),
            ((17, 6, 0, 0), (96, 96), (14, 11)),
        ]
        for pads, size, (x, y) in cases:
            with self.subTest(pads=pads):
                left, top, right, bottom = pads
                w, h = image.width + left + right, image.height + top + bottom
                crop = (x, y, x + w, y + h)
                pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
                engine = Mock()
                engine.generate.return_value = Image.fromarray(pixels), {}
                with patch.object(app, "get_engine", return_value=engine):
                    c, m, raw, paste, adaptive, meta = app.generate(image, *pads, False, "", 101)
                engine.generate.assert_called_once()
                model_c, model_m = engine.generate.call_args.args[:2]
                self.assertEqual(model_c.size, size)
                self.assertEqual(model_m.size, size)
                self.assertEqual(meta["model_crop_box"], list(crop))
                np.testing.assert_array_equal(model_c.crop(crop), c)
                np.testing.assert_array_equal(model_m.crop(crop), m)
                if not top and not bottom:
                    self.assertEqual(model_m.getpixel((x + left, size[1] - 1)), 0)
                    self.assertEqual(model_c.getpixel((x + left, size[1] - 1)), image.getpixel((0, 78)))
                if not left and not right:
                    self.assertEqual(model_m.getpixel((size[0] - 1, y + top)), 0)
                    self.assertEqual(model_c.getpixel((size[0] - 1, y + top)), image.getpixel((64, 0)))
                for output in (c, m, raw, paste, adaptive):
                    self.assertEqual(output.size, (w, h))
                np.testing.assert_array_equal(raw, pixels[y:y + h, x:x + w])
                for output in (paste, adaptive):
                    np.testing.assert_array_equal(output.crop(tuple(meta["keep_bbox"])), image)
                keep = np.asarray(m) == 0
                np.testing.assert_array_equal(np.asarray(paste)[~keep], np.asarray(raw)[~keep])

    def test_generate_one_call(self):
        engine = Mock()
        engine.generate.return_value = Image.new("RGB", (512, 512), (120, 120, 120)), {}
        image = Image.new("RGB", (384, 512), (130, 140, 150))
        with patch.object(app, "get_engine", return_value=engine):
            c, m, g, paste, adaptive, meta = app.generate(
                image, 0, 0, 128, 0, False, "custom prompt", 101
            )
        engine.generate.assert_called_once()
        call = engine.generate.call_args
        self.assertEqual(call.args[2], "custom prompt")
        self.assertEqual(call.kwargs["strength"], 0)
        self.assertEqual(call.kwargs["seed"], 101)
        keep = np.asarray(m) == 0
        self.assertTrue(meta["exact_preservation"])
        np.testing.assert_array_equal(np.asarray(adaptive)[keep], np.asarray(c)[keep])
        np.testing.assert_array_equal(np.asarray(paste)[~keep], np.asarray(g)[~keep])
        np.testing.assert_array_equal(np.asarray(adaptive)[:, 416:], np.asarray(g)[:, 416:])
