"""End-to-end conversion and command regression tests."""

import base64
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from dstool import cli
from dstool.converters.json2yolo import convert_json2yolo


class Json2YoloTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src = self.root / "输入 数据"
        self.src.mkdir()
        self.out = self.root / "输出 数据"

    def sample(self, name, label="bird", empty=False, image=True, embedded=False):
        path = self.src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        picture = Image.new("RGB", (64, 48), "gray")
        data = {"imageWidth": 64, "imageHeight": 48,
                "imagePath": path.with_suffix(".png").name,
                "shapes": [] if empty else [{"label": label, "shape_type": "rectangle",
                                             "points": [[8, 12], [24, 36]]}]}
        if embedded:
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            data["imageData"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        elif image:
            picture.save(path.with_suffix(".png"))
        path.with_suffix(".json").write_text(json.dumps(data), encoding="utf-8")
        return path.with_suffix(".json")

    def convert(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return convert_json2yolo(str(self.src), str(self.out), **kwargs)

    def invoke(self, options, responses=()):
        with patch.object(sys, "argv", ["dstool", "json2yolo"] + options), \
                patch.object(cli, "read_input", side_effect=responses) as reader, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main()
        return reader

    def test_flat_conversion_keeps_negative_and_valid_coordinates(self):
        self.sample("positive")
        self.sample("negative", empty=True)
        result = self.convert()
        self.assertEqual((result["total"], result["objects"], result["copied_images"]), (2, 1, 2))
        self.assertEqual((self.out / "labels/negative.txt").read_text(), "")
        self.assertEqual((self.out / "labels/positive.txt").read_text().strip(),
                         "0 0.250000 0.500000 0.250000 0.500000")
        self.assertFalse((self.out / "images/train").exists())

    def test_split_is_disjoint_paired_and_reproducible(self):
        for i in range(10):
            self.sample(f"sample{i}", label="bird" if i % 2 else "drone", empty=i == 9)
        result = self.convert(split=True, ratios=(0.8, 0.1, 0.1), seed=17)
        self.assertEqual(result["splits"], {"train": 8, "val": 1, "test": 1})
        self.assertEqual(result["classes"], ["bird", "drone"])
        first = {}
        for name, count in result["splits"].items():
            images = {p.stem for p in (self.out / "images" / name).iterdir()}
            labels = {p.stem for p in (self.out / "labels" / name).iterdir()}
            self.assertEqual(images, labels)
            self.assertEqual(len(images), count)
            first[name] = images
        self.assertFalse(first["train"] & first["val"])
        self.assertFalse(first["train"] & first["test"])
        self.assertFalse(first["val"] & first["test"])
        self.out = self.root / "repeat"
        self.convert(split=True, ratios=(8, 1, 1), seed=17)
        for name, expected in first.items():
            self.assertEqual({p.stem for p in (self.out / "images" / name).iterdir()}, expected)

    def test_two_way_split_and_small_sample_allocation(self):
        self.sample("a")
        self.sample("b")
        result = self.convert(split=True, ratios=(0.8, 0.2, 0))
        self.assertEqual(result["splits"], {"train": 1, "val": 1})
        self.assertNotIn("test:", (self.out / "dataset.yaml").read_text(encoding="utf-8"))
        self.assertFalse((self.out / "images/test").exists())

    def test_bad_ratios_and_too_few_images_fail_before_writes(self):
        self.sample("a")
        for ratios in ((0.8, 0.1, 0.2), (1, 0, 0), (0.8, -0.1, 0.3),
                       (float("nan"), 0.1, 0.1), (0.8, 0.3), (8,), (8, 2, 0, 0)):
            with self.subTest(ratios=ratios), self.assertRaises(ValueError):
                self.convert(split=True, ratios=ratios)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            self.convert(split=True)
        self.assertFalse(self.out.exists())

    def test_same_stem_never_overwrites_image_or_label(self):
        self.sample("a/same", label="bird")
        self.sample("b/same", label="drone")
        result = self.convert()
        self.assertEqual(result["total"], 2)
        self.assertEqual({p.name for p in (self.out / "images").iterdir()}, {"same.png", "same__2.png"})
        self.assertTrue((self.out / "labels/same.txt").read_text().startswith("0 "))
        self.assertTrue((self.out / "labels/same__2.txt").read_text().startswith("1 "))

    def test_duplicate_physical_image_rejected_before_writes(self):
        source = self.sample("a")
        (self.src / "other.json").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "同一图片"):
            self.convert(split=True)
        self.assertFalse(self.out.exists())

    def test_missing_image_kept_flat_but_excluded_from_split(self):
        self.sample("missing", image=False)
        result = self.convert()
        self.assertEqual(result["missing_images"], 1)
        self.assertEqual(result["total"], 1)
        self.out = self.root / "split"
        for name in ("a", "b", "c"):
            self.sample(name)
        result = self.convert(split=True)
        self.assertEqual((result["total"], result["missing_images"], result["skipped"]), (3, 1, 1))

    def test_embedded_image_counts_and_pairs(self):
        for name in ("a", "b", "c"):
            self.sample(name, embedded=True)
        result = self.convert(split=True)
        self.assertEqual(result["copied_images"], 3)
        self.assertEqual(len(list((self.out / "images").rglob("*.png"))), 3)

    def test_invalid_json_and_dimensions_skip_without_false_success(self):
        (self.src / "bad.json").write_text("null")
        path = self.sample("invalid")
        data = json.loads(path.read_text())
        data["imageWidth"] = "bad"
        path.write_text(json.dumps(data))
        result = self.convert()
        self.assertEqual(result["skipped"], 2)
        self.assertIn("error", result)
        self.assertFalse(self.out.exists())

    def test_output_overlap_and_nonempty_are_rejected(self):
        self.sample("a")
        for output in (self.src, self.src / "result", self.root):
            self.out = output
            with self.assertRaises(ValueError):
                self.convert()
        self.out = self.root / "existing"
        self.out.mkdir()
        marker = self.out / "keep.txt"
        marker.write_text("keep")
        with self.assertRaises(ValueError):
            self.convert()
        self.assertEqual(marker.read_text(), "keep")

    def test_broken_images_and_mismatched_dimensions_are_skipped(self):
        self.sample("broken")
        (self.src / "broken.png").write_bytes(b"invalid image")
        path = self.sample("wrong_size")
        data = json.loads(path.read_text())
        data["imageWidth"] = 999
        path.write_text(json.dumps(data))
        self.sample("valid")
        result = self.convert()
        self.assertEqual((result["total"], result["skipped"]), (1, 2))
        self.assertEqual({p.stem for p in (self.out / "images").iterdir()}, {"valid"})

    def test_cli_default_flat_does_not_prompt(self):
        self.sample("a")
        reader = self.invoke(["-src", str(self.src), "-output", str(self.out)])
        reader.assert_not_called()
        self.assertTrue((self.out / "labels/a.txt").exists())

    def test_cli_interactive_yes_and_invalid_answer_retry(self):
        for name in ("a", "b", "c"):
            self.sample(name)
        reader = self.invoke([], [str(self.src), str(self.out), "bad", "y", "8:0", "1：2"])
        self.assertEqual(reader.call_count, 6)
        self.assertEqual(len(list((self.out / "images/val").iterdir())), 2)

    def test_default_and_custom_split_layout(self):
        for i in range(10):
            self.sample(f"sample{i}")
        for index, (options, expected) in enumerate([
                (["--split"], (8, 2)), (["--ratio", "7：3"], (7, 3)),
                (["--ratios", "0.6", "0.4"], (6, 4)),
                (["--split", "--ratios", "7:2:1"], (7, 2, 1)),
                ([], (8, 2))]):
            with self.subTest(options=options):
                out = self.root / f"run{index}"
                if options:
                    self.invoke(["-src", str(self.src), "-output", str(out)] + options)
                else:
                    self.invoke([], [str(self.src), str(out), "y", ""])
                yaml = (out / "dataset.yaml").read_text(encoding="utf-8")
                seen = set()
                for name, count in zip(("train", "val", "test"), expected):
                    images = {p.stem for p in (out / "images" / name).iterdir()}
                    self.assertEqual(len(images), count)
                    self.assertTrue(seen.isdisjoint(images))
                    seen.update(images)
                    self.assertIn(f"{name}: images/{name}", yaml)
                    for folder in ("labels", "visualizations"):
                        self.assertEqual(images, {p.stem for p in (out / folder / name).iterdir()})
                if len(expected) == 2:
                    self.assertNotIn("test:", yaml)
                    self.assertFalse((out / "images/test").exists())

    def test_cli_interactive_default_no(self):
        self.sample("a")
        self.invoke([], [str(self.src), str(self.out), ""])
        self.assertTrue((self.out / "labels/a.txt").exists())

    def test_cli_explicit_off_skips_question(self):
        self.sample("a")
        reader = self.invoke(["--no-split"], [str(self.src), str(self.out)])
        self.assertEqual(reader.call_count, 2)

    def test_cli_split_custom_ratio_and_alias(self):
        self.sample("a")
        self.sample("b")
        self.invoke(["-src", str(self.src), "-output", str(self.out), "-split",
                     "--ratios", "0.8", "0.2", "0", "--seed", "99"])
        self.assertEqual(len(list((self.out / "images/train").iterdir())), 1)

    def test_cli_conflicting_flags_and_invalid_ratio_fail(self):
        with self.assertRaises(SystemExit):
            self.invoke(["--split", "--no-split"])
        with self.assertRaises(SystemExit):
            self.invoke(["--no-split", "--ratios", "8:2"])
        with self.assertRaises(SystemExit):
            self.invoke(["--ratio", "8::2"])

    def test_legacy_pipe_with_only_paths_keeps_flat_layout(self):
        self.sample("a")
        process = subprocess.run([sys.executable, "-m", "dstool", "json2yolo"],
                                 input=f'{self.src}\n{self.out}\n',
                                 capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue((self.out / "images/a.png").is_file())
        self.assertTrue((self.out / "labels/a.txt").is_file())
        self.assertNotIn("留空使用 8:2", process.stdout)

    def test_redirected_stdin_runs_full_interactive_command(self):
        for name in ("a", "b", "c"):
            self.sample(name)
        process = subprocess.run([sys.executable, "-m", "dstool", "json2yolo"],
                                 input=f'"{self.src}"\n"{self.out}"\ny\n',
                                 capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue((self.out / "images/train").exists())


if __name__ == "__main__":
    unittest.main()
