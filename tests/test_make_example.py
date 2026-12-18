"""Check example export without reading checkpoints or loading Gradio."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts import make_example as example


class ExampleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "project"
        (root / "docs").mkdir(parents=True)
        self.readme = root / "README.md"
        self.readme.write_text("Intro\n<!-- example:start -->\n<!-- example:end -->\nResults\n")
        self.output = root / "docs/examples"
        self.photo = root.parent / "private.png"
        exif = Image.Exif()
        exif[274], exif[315] = 6, "private name"
        Image.new("RGB", (800, 600), (90, 70, 150)).save(self.photo, exif=exif)

        self.engine = Mock()
        self.engine.generate.return_value = Image.new("RGB", (512, 512), (80, 90, 120)), {}
        self.enterContext(patch.object(example, "ROOT", root))
        self.enterContext(patch.object(example.app, "get_engine", return_value=self.engine))

    def test_export_and_replace(self):
        source = self.photo.read_bytes()
        example.make_example(self.photo)
        self.engine.generate.assert_called_once()
        files = {"input", "condition", "paste", "rabh", "paste_detail", "rabh_detail"}
        self.assertEqual({p.name for p in self.output.iterdir()}, {f"{s}.png" for s in files} | {"settings.json"})
        settings = json.loads((self.output / "settings.json").read_text())
        self.assertEqual(settings["input_size"], [384, 512])
        self.assertEqual(settings["canvas_size"], [512, 512])
        self.assertEqual(settings["detail_bbox"], [320, 208, 448, 304])
        self.assertNotIn("private", json.dumps(settings))
        text = self.readme.read_text()
        self.assertTrue(text.startswith("Intro\n"))
        self.assertTrue(text.endswith("\nResults\n"))
        for name in files:
            self.assertIn(f"docs/examples/{name}.png", text)
            with Image.open(self.output / f"{name}.png") as img:
                self.assertFalse(img.getexif())
        for name in ("paste", "rabh"):
            with Image.open(self.output / f"{name}.png") as full:
                expected = full.crop(settings["detail_bbox"]).resize((512, 384), Image.Resampling.NEAREST)
            with Image.open(self.output / f"{name}_detail.png") as detail:
                np.testing.assert_array_equal(detail, expected)
        with self.assertRaises(FileExistsError):
            example.make_example(self.photo)
        self.engine.generate.assert_called_once()
        example.make_example(self.photo, replace=True)
        self.assertEqual(self.readme.read_text(), text)
        self.assertEqual(self.photo.read_bytes(), source)

    def test_failed_inference_does_not_touch_existing_example(self):
        self.output.mkdir()
        old = self.output / "settings.json"
        old.write_text("{}")
        before = self.readme.read_bytes()
        self.engine.generate.side_effect = RuntimeError("Model unavailable")
        with self.assertRaisesRegex(RuntimeError, "Model unavailable"):
            example.make_example(self.photo, replace=True)
        self.assertEqual(old.read_text(), "{}")
        self.assertEqual(self.readme.read_bytes(), before)
