"""LabelMe JSON → YOLO 格式转换器，可选训练/验证/测试集划分。"""

import base64
import io
import json
import math
import os
import random
import shutil
from typing import Any, Dict, Sequence

from PIL import Image
from tqdm import tqdm

from dstool.utils import (
    find_json_files, load_labelme_json, get_image_path_from_json,
    shapes_to_bboxes, yolo_bbox, get_class_colors,
    generate_bbox_visualization, make_output_dir,
)


DEFAULT_RATIOS = (0.8, 0.2)


def normalize_ratios(ratios):
    """接受两或三份整数权重、和为 1 的小数或冒号分隔的比例。"""
    if isinstance(ratios, str):
        ratios = ratios.replace("：", ":").split(":") if ":" in ratios or "：" in ratios else ratios.split()
    try:
        ratios = tuple(float(value) for value in ratios)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("请输入训练、验证和可选的测试比例，例如 8:2 或 7:2:1") from None
    if len(ratios) == 2:
        ratios += (0.0,)
    weight = sum(ratios)
    if (len(ratios) != 3 or not math.isfinite(weight) or any(r < 0 for r in ratios)
            or ratios[0] <= 0 or ratios[1] <= 0):
        raise ValueError("训练和验证比例必须大于 0，测试比例可省略或为 0，例如 8:2 或 7:2:1")
    if not all(r.is_integer() for r in ratios) and not math.isclose(weight, 1.0, abs_tol=1e-6):
        raise ValueError("请使用整数比例（如 8:2）或总和为 1 的小数（如 0.8 0.2）")
    return tuple(r / weight for r in ratios)


def _split_counts(total: int, ratios: Sequence[float]):
    """按最大余数分配样本，并保证每个启用的分集至少有一张图片。"""
    active = [i for i, ratio in enumerate(ratios) if ratio > 0]
    if total < len(active):
        raise ValueError(f"当前比例至少需要 {len(active)} 张有效图片，实际只有 {total} 张")
    exact = [total * ratio / sum(ratios) for ratio in ratios]
    counts = [int(value) for value in exact]
    order = sorted(active, key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    for i in active:
        if counts[i] == 0:
            donor = max(active, key=lambda j: (counts[j], -j))
            counts[donor] -= 1
            counts[i] += 1
    return counts


def _embedded_image(data):
    """校验内嵌图片，并按真实编码选择扩展名。"""
    encoded = data.get("imageData")
    if not encoded:
        return None, None
    try:
        payload = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(payload)) as image:
            suffix = next((key for key, fmt in Image.registered_extensions().items()
                           if fmt == image.format), ".png")
            if image.format == "JPEG":
                suffix = ".jpg"
            image.verify()
        return payload, suffix
    except (ValueError, TypeError, OSError, SyntaxError):
        return None, None


def convert_json2yolo(source_dir: str, output_dir: str, split: bool = False,
                      ratios: Sequence[float] = DEFAULT_RATIOS,
                      seed: int = 42) -> Dict[str, Any]:
    """转换 LabelMe 标注，可选按图片随机划分 train/val/test。

    split=False 保持 images/、labels/、visualizations/ 平铺结构；
    split=True 默认按 8:2 创建 train/、val/，第三份比例大于 0 时另建 test/。
    同一 seed 和输入排序产生相同划分，不修改源文件。输出需为空目录，
    且不得与源目录相互包含，避免旧数据混入新分集。
    未划分时保留缺图标注；划分时只使用有图片的样本。
    空 shapes 是负样本，输出空标签文件。
    """
    source_dir = os.path.realpath(os.path.abspath(source_dir))
    output_dir = os.path.realpath(os.path.abspath(output_dir))
    if not os.path.isdir(source_dir):
        raise ValueError("源目录不存在或不是文件夹: " + source_dir)
    try:
        common = os.path.commonpath([source_dir, output_dir])
    except ValueError:  # Windows 不同盘符
        common = None
    if common in (source_dir, output_dir):
        raise ValueError("源目录和输出目录不能相同或相互包含")
    if os.path.exists(output_dir) and (
            not os.path.isdir(output_dir) or os.listdir(output_dir)):
        raise ValueError("输出目录必须为空，请使用新目录，避免混入旧数据: " + output_dir)
    if split:
        ratios = normalize_ratios(ratios)

    result = {"total": 0, "objects": 0, "classes": [], "copied_images": 0,
              "visualizations": 0, "missing_images": 0, "skipped": 0,
              "split": split, "splits": {}}
    json_files = sorted(find_json_files(source_dir))
    if not json_files:
        result["error"] = "在源目录中未找到 JSON 文件"
        return result
    print(f"找到 {len(json_files)} 个 JSON 文件")

    records = []
    image_owners = {}
    used_stems = set()
    for json_path in json_files:
        data = load_labelme_json(json_path)
        if data is None:
            result["skipped"] += 1
            continue
        try:
            width = int(data.get("imageWidth", 0))
            height = int(data.get("imageHeight", 0))
            if width <= 0 or height <= 0:
                raise ValueError("图像尺寸必须大于 0")
            bboxes = shapes_to_bboxes(data.get("shapes", []))
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            print(f"  警告: {json_path} 标注无效，跳过: {exc}")
            result["skipped"] += 1
            continue
        clipped = []
        for bbox in bboxes:
            bbox = dict(bbox)
            for axis, limit in (("x", width), ("y", height)):
                for bound in ("min", "max"):
                    key = axis + bound
                    bbox[key] = max(0, min(limit, bbox[key]))
            if bbox["xmax"] > bbox["xmin"] and bbox["ymax"] > bbox["ymin"]:
                clipped.append(bbox)

        image_path = get_image_path_from_json(json_path, data, source_dir)
        if image_path:
            try:
                with Image.open(image_path) as image:
                    actual_size = image.size
                    image.verify()
            except (OSError, ValueError, SyntaxError) as exc:
                print(f"  警告: {image_path} 图片损坏，跳过: {exc}")
                result["skipped"] += 1
                continue
            if actual_size != (width, height):
                print(f"  警告: {json_path} 标注尺寸与图片尺寸不一致，跳过")
                result["skipped"] += 1
                continue
        payload, embedded_suffix = (None, None)
        if not image_path:
            payload, embedded_suffix = _embedded_image(data)
        if not image_path and payload is None:
            result["missing_images"] += 1
            print(f"  警告: {json_path} 找不到图片" +
                  ("，划分时跳过" if split else "，仅输出标注"))
            if split:
                result["skipped"] += 1
                continue
        if image_path:
            image_key = os.path.normcase(os.path.realpath(image_path))
            if image_key in image_owners:
                raise ValueError("多个 JSON 指向同一图片，请先合并标注，避免重复样本: "
                                 + image_owners[image_key] + " / " + json_path)
            image_owners[image_key] = json_path

        image_name = os.path.basename((data.get("imagePath") or "").replace("\\", "/"))
        stem = os.path.splitext(image_name)[0] or os.path.splitext(os.path.basename(json_path))[0]
        suffix = (os.path.splitext(image_path)[1] if image_path else
                  embedded_suffix or os.path.splitext(image_name)[1] or ".jpg")
        candidate = stem
        counter = 2
        while candidate.casefold() in used_stems:
            candidate = f"{stem}__{counter}"
            counter += 1
        used_stems.add(candidate.casefold())
        records.append({"stem": candidate, "suffix": suffix, "bboxes": clipped,
                        "width": width, "height": height, "image": image_path,
                        "payload": payload})

    if not records:
        result["error"] = "没有可转换的有效样本"
        return result
    classes = sorted({bbox["label"] for record in records for bbox in record["bboxes"]})
    class_to_id = {name: i for i, name in enumerate(classes)}
    class_colors = get_class_colors(classes)
    if split:
        counts = _split_counts(len(records), ratios)
        random.Random(seed).shuffle(records)
        groups = {}
        offset = 0
        for name, count in zip(("train", "val", "test"), counts):
            if count:
                groups[name] = records[offset:offset + count]
                offset += count
    else:
        groups = {"": records}

    make_output_dir(output_dir)
    for name, samples in groups.items():
        labels_dir = make_output_dir(os.path.join(output_dir, "labels", name))
        images_dir = make_output_dir(os.path.join(output_dir, "images", name))
        viz_dir = make_output_dir(os.path.join(output_dir, "visualizations", name))
        for record in tqdm(samples, desc="转换 JSON→YOLO" + (" " + name if name else "")):
            stem = record["stem"]
            target_image = os.path.join(images_dir, stem + record["suffix"])
            if record["image"]:
                shutil.copy2(record["image"], target_image)
                result["copied_images"] += 1
            elif record["payload"] is not None:
                with open(target_image, "wb") as handle:
                    handle.write(record["payload"])
                result["copied_images"] += 1
            with open(os.path.join(labels_dir, stem + ".txt"), "w", encoding="utf-8") as handle:
                for bbox in record["bboxes"]:
                    cx, cy, width, height = yolo_bbox(
                        bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"],
                        record["width"], record["height"])
                    handle.write(f"{class_to_id[bbox['label']]} {cx:.6f} {cy:.6f} "
                                 f"{width:.6f} {height:.6f}\n")
            if os.path.isfile(target_image) and generate_bbox_visualization(
                    target_image, record["bboxes"], class_colors,
                    os.path.join(viz_dir, stem + ".jpg")):
                result["visualizations"] += 1
            result["total"] += 1
            result["objects"] += len(record["bboxes"])
        if split:
            result["splits"][name] = len(samples)

    with open(os.path.join(output_dir, "classes.txt"), "w", encoding="utf-8") as handle:
        for name in classes:
            handle.write(name + "\n")
    # JSON 字符串/数组也是合法 YAML，可安全处理路径和类别中的冒号、引号等。
    with open(os.path.join(output_dir, "dataset.yaml"), "w", encoding="utf-8") as handle:
        handle.write("# 由 dstool 自动生成\n")
        handle.write("path: " + json.dumps(output_dir.replace(os.sep, "/"), ensure_ascii=False) + "\n")
        if split:
            for name in groups:
                handle.write(f"{name}: images/{name}\n")
        else:
            handle.write("# 未划分：训练前请另行划分，避免训练与验证使用相同图片。\n")
            handle.write("train: images\nval: images\n")
        handle.write(f"\nnc: {len(classes)}\n")
        handle.write("names: " + json.dumps(classes, ensure_ascii=False) + "\n")
    result["classes"] = classes
    return result
