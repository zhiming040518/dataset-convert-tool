"""Regression coverage for dataset integrity and annotation geometry."""

import contextlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from dstool.converters.crop_dataset import convert_crop_dataset
from dstool.converters.merge_voc import convert_merge_voc
from dstool.utils import (
    get_image_path_from_json,
    load_labelme_json,
    shapes_to_bboxes,
    yolo_bbox,
)


class ConversionRegressions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _voc(self, name, stem):
        root = self.root / name
        (root / "Annotations").mkdir(parents=True)
        (root / "JPEGImages").mkdir()
        (root / "Annotations" / (stem + ".xml")).write_text(
            '<annotation><filename>{0}.png</filename><size><width>16</width>'
            '<height>16</height></size></annotation>'.format(stem), encoding="utf-8")
        Image.new("RGB", (16, 16)).save(root / "JPEGImages" / (stem + ".png"))
        return str(root)

    def test_voc_merge_preserves_training_membership(self):
        train = self._voc("train_source", "training_image")
        val = self._voc("val_source", "validation_image")
        output = self.root / "voc_output"
        with contextlib.redirect_stdout(io.StringIO()):
            convert_merge_voc(train, val, output_dir=str(output))
        sets = output / "ImageSets" / "Main"
        self.assertEqual((sets / "train.txt").read_text().splitlines(), ["training_image"])
        self.assertEqual((sets / "val.txt").read_text().splitlines(), ["validation_image"])
        self.assertEqual((sets / "all.txt").read_text().splitlines(),
                         ["training_image", "validation_image"])

    def test_voc_merge_renames_conflicting_images_across_splits(self):
        train = self._voc("train_source", "same")
        val = self._voc("val_source", "same")
        Image.new("RGB", (16, 16), "red").save(Path(train) / "JPEGImages" / "same.png")
        Image.new("RGB", (16, 16), "blue").save(Path(val) / "JPEGImages" / "same.png")
        output = self.root / "voc_output"
        with contextlib.redirect_stdout(io.StringIO()):
            result = convert_merge_voc(train, val, output_dir=str(output))
        self.assertEqual(result["total_images"], 2)
        sets = output / "ImageSets" / "Main"
        train_stems = (sets / "train.txt").read_text().splitlines()
        val_stems = (sets / "val.txt").read_text().splitlines()
        self.assertFalse(set(train_stems) & set(val_stems))
        for stem, expected in ((train_stems[0], (255, 0, 0)),
                               (val_stems[0], (0, 0, 255))):
            filename = ET.parse(output / "Annotations" / (stem + ".xml")).findtext("filename")
            self.assertEqual(filename, stem + ".png")
            with Image.open(output / "JPEGImages" / filename) as image:
                self.assertEqual(image.getpixel((0, 0)), expected)

    def test_crop_preserves_class_id_meaning(self):
        source = self.root / "yolo"
        (source / "images").mkdir(parents=True)
        (source / "labels").mkdir()
        (source / "classes.txt").write_text("zebra\nant\n", encoding="utf-8")
        Image.new("RGB", (16, 16)).save(source / "images" / "one.png")
        (source / "labels" / "one.txt").write_text("0 0.5 0.5 0.25 0.25\n")
        output = self.root / "crop_output"
        with contextlib.redirect_stdout(io.StringIO()):
            result = convert_crop_dataset(str(source), "crop", str(output), size=8,
                                          visualizations=False, comparisons=False)
        self.assertEqual(result["total_crops"], 1)
        classes = (output / "classes.txt").read_text().splitlines()
        class_id = int(next((output / "labels").glob("*.txt")).read_text().split()[0])
        self.assertEqual(classes[class_id], "zebra")

    def test_crop_yaml_only_names_existing_splits(self):
        source = self.root / "yolo_split"
        (source / "images" / "train").mkdir(parents=True)
        (source / "labels" / "train").mkdir(parents=True)
        (source / "classes.txt").write_text("target\n", encoding="utf-8")
        Image.new("RGB", (16, 16)).save(source / "images" / "train" / "one.png")
        (source / "labels" / "train" / "one.txt").write_text("0 0.5 0.5 0.25 0.25\n")
        output = self.root / "crop_split_output"
        with contextlib.redirect_stdout(io.StringIO()):
            convert_crop_dataset(str(source), "crop", str(output), size=8,
                                 visualizations=False, comparisons=False)
        config = (output / "dataset.yaml").read_text(encoding="utf-8")
        self.assertIn("train: images/train\n", config)
        self.assertNotIn("val:", config)
        self.assertNotIn("test:", config)

    def test_circle_uses_euclidean_radius(self):
        boxes = shapes_to_bboxes([{"label": "target", "shape_type": "circle",
                                   "points": [[10, 10], [13, 14]]}])
        self.assertEqual((boxes[0]["xmin"], boxes[0]["xmax"]), (5, 15))

    def test_yolo_box_clips_pixel_edges(self):
        self.assertEqual(yolo_bbox(-10, 0, 30, 100, 100, 100), (0.15, 0.5, 0.3, 1.0))

    def test_image_search_does_not_use_other_dataset(self):
        source = self.root / "labels"
        source.mkdir()
        other = self.root / "other_dataset"
        other.mkdir()
        Image.new("RGB", (16, 16)).save(other / "shared.png")
        self.assertIsNone(get_image_path_from_json(str(source / "one.json"),
                                                  {"imagePath": "shared.png"}, str(source)))

    def test_image_search_never_returns_annotation_file(self):
        source = self.root / "labels"
        source.mkdir()
        (source / "image.json").write_text("{}")
        self.assertIsNone(get_image_path_from_json(str(source / "one.json"),
                                                  {"imagePath": "image.json"}, str(source)))

    def test_image_search_rejects_ambiguous_recursive_matches(self):
        source = self.root / "dataset"
        for name in ("a", "b"):
            folder = source / name
            folder.mkdir(parents=True)
            Image.new("RGB", (16, 16)).save(folder / "same.png")
        self.assertIsNone(get_image_path_from_json(str(source / "labels" / "one.json"),
                                                  {"imagePath": "same.png"}, str(source)))

    def test_bad_json_structure_is_rejected(self):
        for value in ([], {"shapes": None, "imageWidth": 10, "imageHeight": 10}):
            path = self.root / "bad.json"
            path.write_text(json.dumps(value))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(load_labelme_json(str(path)))

    def test_bad_shapes_do_not_discard_valid_targets(self):
        boxes = shapes_to_bboxes([
            None, {"label": "target", "shape_type": "circle", "points": []},
            {"label": "target", "points": [[0], [1, 2]]},
            {"label": "target", "points": [[0, 0], [4, 5]]},
        ])
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["xmax"], 4)


if __name__ == "__main__":
    unittest.main()
