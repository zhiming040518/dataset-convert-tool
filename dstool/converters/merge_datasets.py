"""合并多个不同类别的 YOLO 数据集为一个多类别数据集

与 merge-yolo（合并同一数据集的 train/val/test 分集）不同，本模块把多个
独立数据集按「类别取并集」合并：

    - 同名类别映射到同一个输出 class_id；
    - 不同名类别统一重新编号，输出 classes.txt 按名称排序；
    - 同一分集内图片主干名冲突时，后来者改名为 <数据集名>_<原名>，
      同名标注文件一起改名，并重映射 class_id。

各数据集自己的 train/val/test 分集会被保留；没有分集结构的数据集归入 train。
"""

import ast
import os
import re
import shutil
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from dstool.converters.merge_yolo import _list_image_files
from dstool.converters.rename_yolo import _discover_splits, sanitize_prefix
from dstool.utils import make_output_dir

# 标准分集名与常见别名（统一成 train/val/test）
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}
STANDARD_SPLITS = ("train", "val", "test")

# 不能当作标注文件与图片配对的元数据文件
META_FILES = {"classes.txt", "data.yaml", "data.yml", "dataset.yaml", "dataset.yml"}

# PyYAML 是可选依赖：安装了就精确解析，没有则用下面的简单兜底
try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None


class SourceSplit:
    """一个待合并的分集"""

    def __init__(self, token: str, images_dir: str, labels_dir: str,
                 images: List[str], label_index: Dict[str, str],
                 duplicate_labels: int):
        self.token = token
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.images = images
        self.label_index = label_index          # {主干名 casefold: 标注路径}
        self.duplicate_labels = duplicate_labels


class SourceDataset:
    """一个输入数据集"""

    def __init__(self, path: str, tag: str, splits: List[SourceSplit],
                 declared: Dict[int, str], class_source: str,
                 used_ids: Set[int]):
        self.path = path
        self.tag = tag
        self.splits = splits
        self.declared = declared                # {原 class_id: 类别名}
        self.class_source = class_source        # classes.txt / data.yaml / 推断
        self.used_ids = used_ids
        self.class_names: Dict[int, str] = {}   # {原 class_id: 输出类名}


class _CopyItem(NamedTuple):
    """一张待复制并重映射标注的图片"""
    src_image: str
    dst_image: str
    src_label: Optional[str]
    dst_label: Optional[str]
    mapping: Dict[int, int]                 # {原 class_id: 输出 class_id}
    token: str
    source_index: int
    old_stem: str
    new_stem: str


# ---------------------------------------------------------------- 读取类别


def _read_classes_file(path: str) -> Dict[int, str]:
    """读取 classes.txt

    保留行号：空行不会让后面的类别 ID 前移。使用 utf-8-sig 兼容 BOM。
    """
    classes: Dict[int, str] = {}
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except OSError:
        return classes

    for class_id, line in enumerate(lines):
        name = line.strip()
        if name:
            classes[class_id] = name
    return classes


def _strip_yaml_scalar(text: str) -> str:
    """去掉 YAML 标量的引号与行尾注释（只处理 names 中常见的简单写法）"""
    text = text.strip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        chars = []
        index = 1
        while index < len(text):
            char = text[index]
            if quote == "'" and char == "'":
                # 单引号内连续两个单引号表示一个单引号
                if index + 1 < len(text) and text[index + 1] == "'":
                    chars.append("'")
                    index += 2
                    continue
                break
            if quote == '"' and char == "\\" and index + 1 < len(text):
                chars.append(text[index + 1])
                index += 2
                continue
            if quote == '"' and char == '"':
                break
            chars.append(char)
            index += 1
        return "".join(chars)

    comment = text.find(" #")
    if comment >= 0:
        text = text[:comment]
    return text.strip()


def _parse_inline_names(text: str) -> List[str]:
    """解析 names: [cat, dog] 写法"""
    text = text.strip()
    # 去掉列表右括号之后的注释 / 其他内容
    end = text.find("]")
    if end >= 0:
        text = text[:end + 1]

    try:
        value = ast.literal_eval(text)
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value
                    if item is not None and str(item).strip()]
    except (ValueError, SyntaxError):
        pass

    inner = text.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    names = [_strip_yaml_scalar(part) for part in inner.split(",")]
    return [name for name in names if name]


def _parse_yaml_names(text: str) -> Dict[int, str]:
    """PyYAML 不可用时，从 YAML 文本中解析 names 字段

    支持三种常见写法::

        names: [cat, dog]
        names:
          - cat
          - dog
        names:
          0: cat
          1: dog
    """
    lines = text.splitlines()
    names: Dict[int, str] = {}
    mode = None
    names_indent = 0

    for index, raw in enumerate(lines):
        line = raw.rstrip()
        stripped = line.strip()
        match = re.match(r"^(\s*)names\s*:\s*(.*)$", line)
        if match:
            names_indent = len(match.group(1))
            rest = re.sub(r"\s+#.*$", "", match.group(2)).strip()
            if rest.startswith("["):
                buffer = rest
                cursor = index + 1
                while "]" not in buffer and cursor < len(lines):
                    buffer += " " + lines[cursor].strip()
                    cursor += 1
                return {i: name for i, name in
                        enumerate(_parse_inline_names(buffer))}
            mode = "block"
            continue

        if mode != "block" or not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(line.lstrip())
        if indent <= names_indent and not stripped.startswith("-"):
            break

        is_list_item = stripped.startswith("-")
        item = stripped[1:].strip() if is_list_item else stripped
        key_match = None if is_list_item else \
            re.match(r"^([0-9]+)\s*:\s*(.*)$", item)
        if key_match:
            class_id = int(key_match.group(1))
            value = _strip_yaml_scalar(key_match.group(2))
            if value:
                names[class_id] = value
            continue

        value = _strip_yaml_scalar(item)
        if value:
            names[len(names)] = value

    return names


def _normalize_yaml_names(value: Any) -> Dict[int, str]:
    """把 YAML 的 names（列表或 {id: 名称} 字典）统一成 {id: 名称}"""
    if isinstance(value, list):
        return {i: str(item).strip() for i, item in enumerate(value)
                if item is not None and str(item).strip()}
    if isinstance(value, dict):
        names: Dict[int, str] = {}
        for key, item in value.items():
            try:
                class_id = int(key)
            except (TypeError, ValueError):
                continue
            name = str(item).strip() if item is not None else ""
            if class_id >= 0 and name:
                names[class_id] = name
        return names
    return {}


def _read_yaml_classes(dataset_dir: str) -> Tuple[Dict[int, str], Optional[str]]:
    """尝试从 data.yaml / dataset.yaml 读取 names 字段"""
    for filename in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
        path = os.path.join(dataset_dir, filename)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                text = f.read()
        except OSError:
            continue

        if yaml is not None:
            try:
                data = yaml.safe_load(text)
                if isinstance(data, dict):
                    names = _normalize_yaml_names(data.get("names"))
                    if names:
                        return names, filename
            except Exception:
                pass

        names = _parse_yaml_names(text)
        if names:
            return names, filename

    return {}, None


def _load_declared_classes(dataset_dir: str) -> Tuple[Dict[int, str], str]:
    """读取数据集声明的类别：classes.txt 优先，其次 data.yaml/dataset.yaml"""
    classes_path = os.path.join(dataset_dir, "classes.txt")
    if os.path.isfile(classes_path):
        declared = _read_classes_file(classes_path)
        if declared:
            return declared, "classes.txt"
        print(f"  警告: {classes_path} 为空，尝试从 data.yaml/dataset.yaml 读取")

    declared, filename = _read_yaml_classes(dataset_dir)
    if declared:
        return declared, filename
    return {}, "推断"


def _scan_used_ids(labels_dir: str) -> Set[int]:
    """扫描标注目录，收集实际出现的 class_id（忽略无法解析的行）"""
    used: Set[int] = set()
    if not os.path.isdir(labels_dir):
        return used

    for name in os.listdir(labels_dir):
        lower = name.lower()
        if not lower.endswith(".txt") or lower in META_FILES:
            continue
        try:
            with open(os.path.join(labels_dir, name), "r",
                      encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split()
                    if not parts:
                        continue
                    try:
                        class_id = int(float(parts[0]))
                    except (ValueError, OverflowError):
                        continue
                    if class_id >= 0:
                        used.add(class_id)
        except OSError:
            continue
    return used


# ---------------------------------------------------------------- 数据集解析


def _register_token(raw_token: Optional[str],
                    registry: Dict[str, str]) -> str:
    """统一分集名，并保证输出目录名大小写不冲突

    registry: {原始分集名 casefold: 输出分集名}
    """
    raw = (raw_token or "train").strip() or "train"
    key = raw.casefold()
    if key in registry:
        return registry[key]

    canonical = SPLIT_ALIASES.get(key, raw)
    for existing in registry.values():
        if existing.casefold() == canonical.casefold():
            registry[key] = existing
            return existing

    used = {name.casefold() for name in registry.values()}
    output = canonical
    suffix = 2
    while output.casefold() in used:
        output = f"{canonical}_{suffix}"
        suffix += 1
    registry[key] = output
    return output


def _build_label_index(labels_dir: str) -> Tuple[Dict[str, str], int]:
    """建立 {主干名 casefold: 标注路径} 索引，并统计大小写重名"""
    index: Dict[str, str] = {}
    duplicates = 0
    if not os.path.isdir(labels_dir):
        return index, duplicates

    for name in sorted(os.listdir(labels_dir)):
        lower = name.lower()
        if not lower.endswith(".txt") or lower in META_FILES:
            continue
        stem = os.path.splitext(name)[0]
        key = stem.casefold()
        if key in index:
            duplicates += 1
            continue
        index[key] = os.path.join(labels_dir, name)
    return index, duplicates


def _load_source(dataset_dir: str, tag: str,
                 token_registry: Dict[str, str]) -> Optional[SourceDataset]:
    """解析一个数据集的目录结构与类别"""
    raw_splits = _discover_splits(dataset_dir)
    splits: List[SourceSplit] = []

    for raw_token, images_dir, labels_dir in raw_splits:
        images = _list_image_files(images_dir)
        if not images:
            continue
        token = _register_token(raw_token, token_registry)
        label_index, duplicates = _build_label_index(labels_dir)
        splits.append(SourceSplit(token, images_dir, labels_dir, images,
                                  label_index, duplicates))

    if not splits:
        print(f"  跳过: [{tag}] 未找到可合并的图片")
        return None

    splits.sort(key=lambda s: (
        STANDARD_SPLITS.index(s.token) if s.token in STANDARD_SPLITS
        else len(STANDARD_SPLITS),
        s.token,
    ))

    declared, class_source = _load_declared_classes(dataset_dir)
    used_ids: Set[int] = set()
    for split in splits:
        used_ids |= _scan_used_ids(split.labels_dir)
        if split.duplicate_labels:
            print(f"  警告: [{tag}] {split.duplicate_labels} 组标注只有大小写不同，"
                  f"已取第一个")

    if class_source == "推断":
        print(f"  警告: [{tag}] 未找到 classes.txt / data.yaml，"
              f"将按 {tag}__class_<id> 生成类别名")

    return SourceDataset(dataset_dir, tag, splits, declared, class_source, used_ids)


def _build_class_union(sources: List[SourceDataset]) -> List[str]:
    """构建全局类别列表，并为每个数据集补全 原 class_id -> 输出类名 映射"""
    explicit: Set[str] = set()
    for source in sources:
        explicit.update(source.declared.values())
        duplicates = len(source.declared) - len(set(source.declared.values()))
        if duplicates:
            print(f"  警告: [{source.tag}] 类别表中有 {duplicates} 个重名类别，"
                  f"将映射到同一个输出类别")

    synthetic: Set[str] = set()

    def make_synthetic(tag: str, class_id: int) -> str:
        """为缺少名称的 class_id 生成不会与任何显式类别冲突的名字"""
        base = f"{tag}__class_{class_id}"
        name = base
        suffix = 2
        while name in explicit or name in synthetic:
            name = f"{base}__{suffix}"
            suffix += 1
        synthetic.add(name)
        return name

    for source in sources:
        mapping = dict(source.declared)
        for class_id in sorted(source.used_ids):
            if class_id not in mapping:
                mapping[class_id] = make_synthetic(source.tag, class_id)
        source.class_names = mapping

    return sorted(explicit | synthetic)


# ---------------------------------------------------------------- 合并计划


def _assign_tags(paths: List[str]) -> List[str]:
    """用数据集目录名生成唯一标签，用于重名文件前缀与推断类别名"""
    tags: List[str] = []
    used: Set[str] = set()

    for index, path in enumerate(paths):
        base = sanitize_prefix(os.path.basename(os.path.normpath(path)))
        if not base:
            base = f"dataset{index + 1}"

        tag = base
        suffix = 2
        while tag.casefold() in used:
            tag = f"{base}_{suffix}"
            suffix += 1
        used.add(tag.casefold())
        tags.append(tag)
    return tags


def _allocate_stem(stem: str, tag: str,
                   used: Set[str]) -> Tuple[str, bool]:
    """为输出图片分配不冲突的主干名

    used 中的键都是 casefold 后的主干名，避免在 Windows 上出现仅大小写不同的重名。
    """
    key = stem.casefold()
    if key not in used:
        used.add(key)
        return stem, False

    base = f"{tag}_{stem}"
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate, True


def _build_plan(sources: List[SourceDataset], output_dir: str,
                name_to_id: Dict[str, int]):
    """生成复制计划与统计信息（不写盘）

    Returns:
        (复制项列表, 每个分集的合计统计, 每个数据集的统计)
    """
    used_by_token: Dict[str, Set[str]] = {}
    items: List[_CopyItem] = []
    split_totals: Dict[str, Dict[str, int]] = {}
    source_stats: List[Dict[str, Any]] = []

    for source_index, source in enumerate(sources):
        mapping = {old_id: name_to_id[name]
                   for old_id, name in source.class_names.items()}
        stats: Dict[str, Any] = {
            "images": 0, "labels": 0, "unlabeled": 0,
            "renamed": 0, "orphan_labels": 0, "splits": {},
        }

        for split in source.splits:
            used = used_by_token.setdefault(split.token, set())
            totals = split_totals.setdefault(
                split.token, {"images": 0, "labels": 0, "renamed": 0})
            split_stats = stats["splits"].setdefault(split.token, {
                "images": 0, "labels": 0, "unlabeled": 0,
                "renamed": 0, "orphan_labels": 0,
            })
            matched = set()

            for image_file in split.images:
                old_stem, ext = os.path.splitext(image_file)
                label_path = split.label_index.get(old_stem.casefold())
                if label_path:
                    matched.add(old_stem.casefold())

                new_stem, renamed = _allocate_stem(old_stem, source.tag, used)
                dst_image = os.path.join(output_dir, "images", split.token,
                                         new_stem + ext)
                dst_label = (
                    os.path.join(output_dir, "labels", split.token,
                                 new_stem + ".txt")
                    if label_path else None
                )

                items.append(_CopyItem(
                    os.path.join(split.images_dir, image_file), dst_image,
                    label_path, dst_label, mapping, split.token,
                    source_index, old_stem, new_stem,
                ))

                split_stats["images"] += 1
                totals["images"] += 1
                if label_path:
                    split_stats["labels"] += 1
                    totals["labels"] += 1
                else:
                    split_stats["unlabeled"] += 1
                if renamed:
                    split_stats["renamed"] += 1
                    totals["renamed"] += 1

            orphan = len(set(split.label_index) - matched)
            split_stats["orphan_labels"] += orphan
            stats["orphan_labels"] += orphan

        for key in ("images", "labels", "unlabeled", "renamed"):
            stats[key] = sum(s[key] for s in stats["splits"].values())
        source_stats.append(stats)

    return items, split_totals, source_stats


# ---------------------------------------------------------------- 写盘


def _remap_label_file(src_path: str, dst_path: str,
                      mapping: Dict[int, int]) -> int:
    """读取标注文件，重映射 class_id 后写入目标文件

    Returns:
        被跳过的无法解析行数
    """
    lines: List[str] = []
    skipped = 0

    with open(src_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            parts = text.split()
            try:
                old_id = int(float(parts[0]))
            except (ValueError, OverflowError):
                skipped += 1
                continue
            new_id = mapping.get(old_id)
            if new_id is None:
                skipped += 1
                continue
            parts[0] = str(new_id)
            lines.append(" ".join(parts))

    with open(dst_path, "w", encoding="utf-8", newline="\n") as f:
        if lines:
            f.write("\n".join(lines) + "\n")
    return skipped


def _execute_plan(items: List[_CopyItem]) -> Dict[int, int]:
    """复制图片并重映射标注

    Returns:
        {数据集下标: 跳过的标注行数}
    """
    created_dirs: Set[str] = set()
    invalid_by_source: Dict[int, int] = {}

    for item in items:
        directories = [os.path.dirname(item.dst_image)]
        if item.dst_label:
            directories.append(os.path.dirname(item.dst_label))
        for directory in directories:
            if directory not in created_dirs:
                os.makedirs(directory, exist_ok=True)
                created_dirs.add(directory)

        shutil.copy2(item.src_image, item.dst_image)

        if item.src_label:
            skipped = _remap_label_file(item.src_label, item.dst_label,
                                        item.mapping)
            invalid_by_source[item.source_index] = (
                invalid_by_source.get(item.source_index, 0) + skipped)

    return invalid_by_source


def _yaml_quote(value: str) -> str:
    """把字符串转成安全的 YAML 双引号标量"""
    text = str(value).replace("\r", " ").replace("\n", " ")
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _write_meta(output_dir: str, classes: List[str],
                tokens: Set[str]) -> None:
    """写出 classes.txt 与 dataset.yaml"""
    with open(os.path.join(output_dir, "classes.txt"), "w",
              encoding="utf-8", newline="\n") as f:
        for name in classes:
            f.write(name + "\n")

    path = os.path.abspath(output_dir).replace(os.sep, "/")
    with open(os.path.join(output_dir, "dataset.yaml"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write("# YOLO 数据集配置文件\n")
        f.write("# 由 dstool merge-datasets 自动生成\n\n")
        f.write(f"path: {_yaml_quote(path)}\n")
        for token in STANDARD_SPLITS:
            if token in tokens:
                f.write(f"{token}: images/{token}\n")

        extra_tokens = sorted(t for t in tokens if t not in STANDARD_SPLITS)
        if extra_tokens:
            f.write("\n# 非标准分集（Ultralytics 不会自动识别，需自行处理）:\n")
            for token in extra_tokens:
                f.write(f"# {token}: images/{token}\n")

        f.write(f"\nnc: {len(classes)}\n")
        if classes:
            f.write("names:\n")
            for name in classes:
                f.write(f"  - {_yaml_quote(name)}\n")
        else:
            f.write("names: []\n")


def _write_merge_map(output_dir: str, sources: List[SourceDataset],
                     items: List[_CopyItem],
                     source_stats: List[Dict[str, Any]],
                     classes: List[str],
                     invalid_by_source: Dict[int, int]) -> str:
    """写出合并映射表，记录类别映射与重命名文件"""
    map_path = os.path.join(output_dir, "merge_map.txt")
    name_to_id = {name: index for index, name in enumerate(classes)}

    with open(map_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# dstool merge-datasets 合并映射表\n")
        f.write("# 输出类别:\n")
        for class_id, name in enumerate(classes):
            f.write(f"#   {class_id} = {name}\n")
        f.write("\n")

        for index, source in enumerate(sources):
            stats = source_stats[index]
            f.write(f"[数据集 {index + 1}] {source.tag}\n")
            f.write(f"路径: {source.path}\n")
            f.write(f"类别来源: {source.class_source}\n")

            if source.class_names:
                pairs = ", ".join(
                    f"{old_id}({name}) -> {name_to_id[name]}"
                    for old_id, name in sorted(source.class_names.items()))
                f.write(f"类别映射: {pairs}\n")

            f.write(f"合计: 图片 {stats['images']}, 标注 {stats['labels']}, "
                    f"无标注 {stats['unlabeled']}, 重命名 {stats['renamed']}, "
                    f"孤立标注 {stats['orphan_labels']}\n")
            for token in sorted(stats["splits"]):
                s = stats["splits"][token]
                f.write(f"  [{token}] 图片 {s['images']}, 标注 {s['labels']}, "
                        f"无标注 {s['unlabeled']}, 重命名 {s['renamed']}, "
                        f"孤立标注 {s['orphan_labels']}\n")

            renames = [item for item in items
                       if item.source_index == index
                       and item.old_stem != item.new_stem]
            if renames:
                f.write("  重命名文件:\n")
                for item in renames:
                    f.write(f"    [{item.token}] "
                            f"{os.path.basename(item.src_image)} -> "
                            f"{os.path.basename(item.dst_image)}\n")

            if invalid_by_source.get(index):
                f.write(f"  跳过无法解析的标注行: "
                        f"{invalid_by_source[index]}\n")
            f.write("\n")

    return map_path


# ---------------------------------------------------------------- 路径与校验


def _norm_path(path: str) -> str:
    """规范化路径用于比较（Windows 下忽略大小写）"""
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def _is_within(path: str, parent: str) -> bool:
    """判断 path 是否等于 parent 或位于 parent 内部"""
    child_path = _norm_path(path)
    parent_path = _norm_path(parent)
    if child_path == parent_path:
        return True
    try:
        return os.path.commonpath([child_path, parent_path]) == parent_path
    except ValueError:
        # 不同盘符
        return False


def _resolve_sources(dataset_dirs: List[str]) -> List[str]:
    """校验并去重输入目录"""
    resolved: List[str] = []
    seen: Set[str] = set()

    for raw in dataset_dirs:
        text = str(raw).strip().strip('"').strip("'")
        if not text:
            continue
        path = os.path.abspath(os.path.expanduser(text))
        if not os.path.isdir(path):
            print(f"错误: 数据集目录不存在 - {path}")
            continue

        key = _norm_path(path)
        if key in seen:
            print(f"  提示: 重复的数据集路径已跳过 - {path}")
            continue
        seen.add(key)
        resolved.append(path)

    for path in resolved:
        for other in resolved:
            if path != other and _is_within(path, other):
                print(f"  警告: {path} 位于 {other} 内部，可能重复扫描")

    return resolved


def _validate_output(output_dir: str, sources: List[str]) -> Optional[str]:
    """检查输出目录是否安全；返回错误信息，None 表示可以写入"""
    if os.path.exists(output_dir) and not os.path.isdir(output_dir):
        return f"输出路径已存在且不是文件夹 - {output_dir}"
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        return (f"输出目录非空，为避免残留文件混入训练数据已中止 - {output_dir}\n"
                f"  请清空该目录或换一个输出路径")
    for source in sources:
        if _is_within(output_dir, source):
            return f"输出目录不能位于源数据集内部 - {source}"
    return None


# ---------------------------------------------------------------- 入口


def _empty_result(error: Optional[str] = None) -> Dict[str, Any]:
    """失败时返回的空结果"""
    return {
        "format": "yolo",
        "output_dir": None,
        "total_images": 0,
        "total_labels": 0,
        "classes": [],
        "splits": {},
        "datasets": [],
        "renamed": 0,
        "unlabeled": 0,
        "orphan_labels": 0,
        "invalid_label_lines": 0,
        "merge_map": None,
        "error": error,
    }


def _ordered_tokens(split_totals: Dict[str, Dict[str, int]]) -> List[str]:
    """按 train/val/test 优先、其余字典序返回分集名"""
    standard = [token for token in STANDARD_SPLITS if token in split_totals]
    extra = sorted(token for token in split_totals
                   if token not in STANDARD_SPLITS)
    return standard + extra


def convert_merge_datasets(dataset_dirs: List[str],
                           output_dir: str = "merged_dataset") -> Dict[str, Any]:
    """合并多个不同类别的 YOLO 数据集为一个多类别数据集

    同名类别取并集并统一重编号；同一分集内图片主干名冲突时，
    后来者改名为 <数据集名>_<原名>，标注同步改名并重映射 class_id。

    Args:
        dataset_dirs: 要合并的 YOLO 数据集根目录列表
        output_dir: 输出目录（必须不存在或为空）

    Returns:
        包含合并统计信息的字典；失败时 error 字段非 None
    """
    if not dataset_dirs:
        print("错误: 至少需要提供一个数据集目录")
        return _empty_result("没有输入数据集")
    if not output_dir:
        print("错误: 需要提供输出目录")
        return _empty_result("没有输出目录")

    output_dir = os.path.abspath(output_dir)
    sources_in = _resolve_sources(dataset_dirs)
    if not sources_in:
        print("错误: 没有有效的数据集目录")
        return _empty_result("没有有效的数据集目录")

    tags = _assign_tags(sources_in)
    token_registry: Dict[str, str] = {}
    sources: List[SourceDataset] = []

    for path, tag in zip(sources_in, tags):
        source = _load_source(path, tag, token_registry)
        if source is None:
            continue
        sources.append(source)
        image_count = sum(len(split.images) for split in source.splits)
        print(f"  [{tag}] {image_count} 张图片, "
              f"类别来源: {source.class_source}")

    if not sources:
        print("错误: 没有找到可合并的 YOLO 图片")
        return _empty_result("没有可合并的图片")

    problem = _validate_output(output_dir, sources_in)
    if problem:
        print(f"错误: {problem}")
        return _empty_result(problem)

    classes = _build_class_union(sources)
    print(f"合并类别 ({len(classes)} 类): "
          f"{', '.join(classes) if classes else '无'}")
    if not classes:
        print("  警告: 没有任何类别，输出数据集将无法用于检测训练")

    name_to_id = {name: index for index, name in enumerate(classes)}
    items, split_totals, source_stats = _build_plan(
        sources, output_dir, name_to_id)
    if not items:
        print("错误: 没有找到可合并的图片")
        return _empty_result("没有可合并的图片")

    if "train" not in split_totals:
        print("  警告: 输出中没有 train 分集，dataset.yaml 不会生成 train 字段")

    make_output_dir(output_dir)
    print(f"\n开始复制 {len(items)} 张图片 ...")
    try:
        invalid_by_source = _execute_plan(items)
    except OSError as exc:
        print(f"错误: 写入输出目录失败 - {exc}")
        print(f"  输出目录可能不完整，请手动删除后重试: {output_dir}")
        return _empty_result(str(exc))

    _write_meta(output_dir, classes, set(split_totals))
    merge_map = _write_merge_map(output_dir, sources, items, source_stats,
                                 classes, invalid_by_source)

    total_images = sum(stats["images"] for stats in source_stats)
    total_labels = sum(stats["labels"] for stats in source_stats)
    renamed = sum(stats["renamed"] for stats in source_stats)
    unlabeled = sum(stats["unlabeled"] for stats in source_stats)
    orphan = sum(stats["orphan_labels"] for stats in source_stats)
    invalid = sum(invalid_by_source.values())

    datasets = []
    for source, stats in zip(sources, source_stats):
        datasets.append({
            "path": source.path,
            "tag": source.tag,
            "class_source": source.class_source,
            "classes": sorted(set(source.class_names.values())),
            "images": stats["images"],
            "labels": stats["labels"],
            "unlabeled": stats["unlabeled"],
            "renamed": stats["renamed"],
            "orphan_labels": stats["orphan_labels"],
            "splits": stats["splits"],
        })

    for token in _ordered_tokens(split_totals):
        stats = split_totals[token]
        renamed_text = f", {stats['renamed']} 个重命名" if stats["renamed"] else ""
        print(f"  [{token}] {stats['images']} 张图片, "
              f"{stats['labels']} 个标注{renamed_text}")

    print(f"\n[OK] 合并完成！数据集已保存至: {output_dir}")
    if renamed:
        print(f"  文件名冲突重命名: {renamed} 个（详见 merge_map.txt）")

    return {
        "format": "yolo",
        "output_dir": output_dir,
        "total_images": total_images,
        "total_labels": total_labels,
        "classes": classes,
        "splits": split_totals,
        "datasets": datasets,
        "renamed": renamed,
        "unlabeled": unlabeled,
        "orphan_labels": orphan,
        "invalid_label_lines": invalid,
        "merge_map": merge_map,
        "error": None,
    }
