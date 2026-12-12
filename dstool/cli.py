"""dstool 命令行接口"""

import argparse
import os
import sys
import textwrap
from typing import Optional, Tuple

from dstool.interactive import normalize_path, read_input

# Windows 终端编码兼容处理
if sys.platform == "win32":
    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _absolute_path(value: str) -> str:
    """Normalize pasted paths before resolving them against the working directory."""
    return os.path.abspath(normalize_path(value))


def _get_input_path(prompt: str, default: str) -> str:
    """交互式获取输入路径"""
    user_input = read_input(prompt, is_path=True).strip()
    if not user_input:
        if not default:
            return ""
        return _absolute_path(default)
    return _absolute_path(user_input)


def _get_output_path(prompt: str, default: str) -> str:
    """交互式获取输出路径"""
    user_input = read_input(prompt, is_path=True).strip()
    if not user_input:
        return _absolute_path(default)
    return _absolute_path(user_input)


def _get_size(prompt: str, default: int):
    """交互式获取裁剪尺寸，支持 512 或 640x480 写法

    Returns:
        原样返回用户输入（由 convert_crop_dataset 统一解析），空输入返回默认值
    """
    user_input = read_input(prompt).strip()
    if not user_input:
        return default

    from dstool.converters.crop_dataset import parse_size
    try:
        parse_size(user_input)
    except ValueError:
        print(f"  输入无效，使用默认值 {default}x{default}")
        return default
    return user_input


def _get_int(prompt: str, default: int) -> int:
    """交互式获取正整数输入"""
    user_input = read_input(prompt).strip()
    if not user_input:
        return default
    try:
        value = int(user_input)
    except ValueError:
        print(f"  输入无效，使用默认值 {default}")
        return default
    if value <= 0:
        print(f"  需为正整数，使用默认值 {default}")
        return default
    return value


def _resolve_paths(src: Optional[str], output: Optional[str],
                   src_prompt: str, output_suffix: str) -> Tuple[str, str]:
    """统一处理路径解析

    规则:
        - src 未给 → 交互模式提示输入（默认当前目录）
        - src 已给 → 直接使用
        - output 未给 → 交互模式提示输入，默认在源目录的同级目录下创建文件夹
        - output 已给 → 直接使用

    Args:
        src: -src 参数传入的源路径
        output: -output 参数传入的输出路径
        src_prompt: 交互模式下的输入提示
        output_suffix: 输出文件夹名（如 "VOCdevkit"），自动放在源目录同级

    Returns:
        (source_dir, output_dir) 绝对路径
    """
    # 解析源路径：-src 未给则进入交互模式
    if src:
        source_dir = _absolute_path(src)
    else:
        source_dir = _get_input_path(src_prompt, os.getcwd())

    # 计算输出默认路径：始终在源目录的同级目录下
    source_parent = os.path.dirname(source_dir)
    # 处理根目录边界情况（如 C:\ 或 /）
    if source_parent == source_dir or not source_parent:
        output_default = os.path.join(source_dir, output_suffix)
    else:
        output_default = os.path.join(source_parent, output_suffix)

    # 解析输出路径
    if output:
        output_dir = _absolute_path(output)
    else:
        output_dir = _get_output_path(
            f"请输入输出路径 (留空使用 {output_default}): ",
            output_default
        )

    return source_dir, output_dir


def _cmd_json2voc(args):
    """json2voc 命令处理"""
    from dstool.converters.json2voc import convert_json2voc
    src, out = _resolve_paths(
        args.src, args.output,
        "请输入包含JSON文件的路径 (留空使用当前目录): ",
        "VOCdevkit"
    )
    print(f"\n源路径:   {src}")
    print(f"输出路径: {out}\n")
    result = convert_json2voc(src, out)
    print(f"\n[OK] 转换完成！数据集已保存至: {os.path.abspath(out)}")
    print(f"  共处理 {result['total']} 个JSON文件，{result['objects']} 个标注对象")
    print(f"  复制了 {result.get('copied_images', 0)} 张图片")
    print(f"  生成了 {result.get('visualizations', 0)} 张可视化图")
    print(f"  类别: {', '.join(result['classes']) if result['classes'] else '无'}")


def _cmd_json2yolo(args):
    """json2yolo 命令处理"""
    from dstool.converters.json2yolo import DEFAULT_RATIOS, convert_json2yolo, normalize_ratios
    split = args.split
    ratios = DEFAULT_RATIOS
    interactive = args.src is None and args.output is None
    if args.ratios is not None:
        if split is False:
            raise SystemExit("错误: --ratios 不能与 --no-split 同用")
        split = True
        try:
            ratios = normalize_ratios(" ".join(args.ratios))
        except ValueError as exc:
            raise SystemExit(f"错误: {exc}")
    src, out = _resolve_paths(
        args.src, args.output,
        "请输入包含JSON文件的路径 (留空使用当前目录): ",
        "YOLO_dataset"
    )
    if split is None and interactive:
        while True:
            try:
                answer = read_input("是否自动划分数据集？[y/N] (回车不划分): ").strip().lower()
            except EOFError:
                # 旧脚本可能只传入源路径和输出路径。
                if sys.stdin.isatty():
                    raise
                answer = ""
            if answer in ("", "n", "no", "否", "2", "0"):
                split = False
                break
            if answer in ("y", "yes", "是", "1"):
                split = True
                break
            print("  请输入 y 或 n")
        while split:
            try:
                value = read_input("训练:验证[:测试] 比例 (留空使用 8:2，可输入 7:2:1): ").strip()
                ratios = normalize_ratios(value or DEFAULT_RATIOS)
                break
            except EOFError:
                # 兼容只提供路径和 y 的旧管道脚本。
                if sys.stdin.isatty():
                    raise
                break
            except ValueError as exc:
                print(f"  {exc}")
    split = bool(split)
    print(f"\n源路径:   {src}")
    print(f"输出路径: {out}\n")
    print("数据集划分: " + ("开启" if split else "关闭"))
    try:
        result = convert_json2yolo(src, out, split=split,
                                  ratios=ratios, seed=args.seed)
    except (ValueError, OSError) as exc:
        raise SystemExit("错误: " + str(exc))
    if result.get("error"):
        raise SystemExit("错误: " + result["error"])
    print(f"\n[OK] 转换完成！数据集已保存至: {os.path.abspath(out)}")
    print(f"  共处理 {result['total']} 个JSON文件，{result['objects']} 个标注对象")
    print(f"  复制了 {result.get('copied_images', 0)} 张图片")
    print(f"  生成了 {result.get('visualizations', 0)} 张可视化图")
    print(f"  类别 ({len(result['classes'])} 类): {', '.join(result['classes']) if result['classes'] else '无'}")
    if result["splits"]:
        print("  分集: " + ", ".join(f"{name}={count}" for name, count in result["splits"].items()))
    if result["missing_images"] or result["skipped"]:
        print(f"  缺图 {result['missing_images']} 个，跳过 {result['skipped']} 个文件")


def _cmd_voc2yolo(args):
    """voc2yolo 命令处理"""
    from dstool.converters.voc2yolo import convert_voc2yolo
    src, out = _resolve_paths(
        args.src, args.output,
        "请输入包含XML文件的路径 (留空使用当前目录): ",
        "YOLO_from_VOC"
    )
    print(f"\n源路径:   {src}")
    print(f"输出路径: {out}\n")
    result = convert_voc2yolo(src, out)
    print(f"\n[OK] 转换完成！数据集已保存至: {os.path.abspath(out)}")
    print(f"  共处理 {result['total']} 个XML文件，{result['objects']} 个标注对象")
    print(f"  复制了 {result.get('copied_images', 0)} 张图片")
    print(f"  生成了 {result.get('visualizations', 0)} 张可视化图")
    print(f"  类别 ({len(result['classes'])} 类): {', '.join(result['classes']) if result['classes'] else '无'}")


def _cmd_json2mask(args):
    """json2mask 命令处理"""
    from dstool.converters.json2mask import convert_json2mask
    src, out = _resolve_paths(
        args.src, args.output,
        "请输入包含JSON文件的路径 (留空使用当前目录): ",
        "Masks"
    )
    print(f"\n源路径:   {src}")
    print(f"输出路径: {out}\n")
    result = convert_json2mask(src, out)
    print(f"\n[OK] 转换完成！掩码已保存至: {os.path.abspath(out)}")
    print(f"  共处理 {result['total']} 个JSON文件，生成 {result['masks']} 个掩码图像")
    print(f"  复制了 {result.get('copied_images', 0)} 张图片")
    print(f"  生成了 {result.get('visualizations', 0)} 张可视化图")
    print(f"  类别 ({len(result['classes'])} 类): {', '.join(result['classes']) if result['classes'] else '无'}")


def _cmd_merge_yolo(args):
    """merge-yolo 命令处理"""
    from dstool.converters.merge_yolo import convert_merge_yolo

    has_args = args.train or args.val or args.test or args.output

    if not has_args:
        # 纯交互模式
        print("合并 YOLO 数据集（训练/验证/测试）\n")
        src_train = _get_input_path(
            "请输入训练集路径 (留空跳过): ", ""
        )
        src_val = _get_input_path(
            "请输入验证集路径 (留空跳过): ", ""
        )
        src_test = _get_input_path(
            "请输入测试集路径 (留空跳过): ", ""
        )
        train_dir = src_train if src_train else None
        val_dir = src_val if src_val else None
        test_dir = src_test if src_test else None
    else:
        # 参数模式
        train_dir = _absolute_path(args.train) if args.train else None
        val_dir = _absolute_path(args.val) if args.val else None
        test_dir = _absolute_path(args.test) if args.test else None

    if not train_dir and not val_dir and not test_dir:
        print("错误: 至少需要提供一个输入目录 (-train / -val / -test)")
        return

    # 计算默认输出路径：优先训练集同级 → 验证集同级 → 测试集同级 → 当前目录
    base_dir = train_dir or val_dir or test_dir
    default_output = os.path.join(os.path.dirname(base_dir), "merged_dataset")

    if not has_args:
        output = _get_input_path(
            "请输入输出路径: ",
            default_output
        )
    else:
        if args.output:
            output = _absolute_path(args.output)
        else:
            output = default_output

    print(f"\n输出路径: {output}\n")
    result = convert_merge_yolo(train_dir, val_dir, test_dir, output)
    splits_info = result.get("splits", {})
    for split_name in ["train", "val", "test"]:
        if split_name in splits_info:
            s = splits_info[split_name]
            print(f"  {split_name}: {s['images']} 图片, {s['labels']} 标注")
    print(f"  总类别 ({len(result['classes'])} 类): {', '.join(result['classes']) if result['classes'] else '无'}")


def _cmd_merge_voc(args):
    """merge-voc 命令处理"""
    from dstool.converters.merge_voc import convert_merge_voc

    has_args = args.train or args.val or args.test or args.output

    if not has_args:
        print("合并 VOC 数据集（训练/验证/测试）\n")
        src_train = _get_input_path("请输入训练集路径 (留空跳过): ", "")
        src_val = _get_input_path("请输入验证集路径 (留空跳过): ", "")
        src_test = _get_input_path("请输入测试集路径 (留空跳过): ", "")
        train_dir = src_train if src_train else None
        val_dir = src_val if src_val else None
        test_dir = src_test if src_test else None
    else:
        train_dir = _absolute_path(args.train) if args.train else None
        val_dir = _absolute_path(args.val) if args.val else None
        test_dir = _absolute_path(args.test) if args.test else None

    if not train_dir and not val_dir and not test_dir:
        print("错误: 至少需要提供一个输入目录 (-train / -val / -test)")
        return

    # 计算默认输出路径：优先训练集同级 → 验证集同级 → 测试集同级 → 当前目录
    base_dir = train_dir or val_dir or test_dir
    default_output = os.path.join(os.path.dirname(base_dir), "merged_VOC")

    if not has_args:
        output = _get_input_path(
            "请输入输出路径: ",
            default_output
        )
    else:
        if args.output:
            output = _absolute_path(args.output)
        else:
            output = default_output

    print(f"\n输出路径: {output}\n")
    result = convert_merge_voc(train_dir, val_dir, test_dir, output)
    splits_info = result.get("splits", {})
    for split_name in ["train", "val", "test"]:
        if split_name in splits_info:
            s = splits_info[split_name]
            print(f"  {split_name}: {s['xml']} 个 XML, {s['images']} 张图片")
    print(f"  合计: {result['total_xml']} 个 XML, {result['total_images']} 张图片")


def _parse_dataset_paths(text: str):
    """把交互输入拆成多个路径

    整行本身是有效目录时按单个路径处理，避免误拆路径中的逗号；
    否则按逗号 / 分号分隔。支持从资源管理器拖入带引号的路径。
    """
    text = text.strip().strip('"').strip("'")
    if os.path.isdir(os.path.expanduser(text)):
        return [text]

    parts = text.replace(";", ",").split(",")
    return [part.strip().strip('"').strip("'")
            for part in parts if part.strip()]


def _prompt_dataset_dirs():
    """交互式收集要合并的数据集目录"""
    dataset_dirs = []
    seen = set()

    while True:
        prompt = (f"请输入第 {len(dataset_dirs) + 1} 个数据集路径 "
                  f"(留空结束，可一次输入多个用逗号分隔): ")
        line = read_input(prompt, is_path=True).strip()
        if not line:
            break

        for raw in _parse_dataset_paths(line):
            path = _absolute_path(raw)
            if not os.path.isdir(path):
                print(f"  路径不存在或不是文件夹，已跳过: {path}")
                continue
            key = os.path.normcase(os.path.realpath(path))
            if key in seen:
                print(f"  重复路径，已跳过: {path}")
                continue
            seen.add(key)
            dataset_dirs.append(path)

    if not dataset_dirs:
        print("错误: 至少需要一个有效的数据集目录")
    return dataset_dirs


def _default_merged_output(first_path: str) -> str:
    """输出目录默认放在第一个数据集同级"""
    first = _absolute_path(first_path)
    parent = os.path.dirname(first)
    if not parent or parent == first:
        parent = os.getcwd()
    return os.path.join(parent, "merged_dataset")


def _cmd_merge_datasets(args):
    """merge-datasets 命令处理"""
    from dstool.converters.merge_datasets import convert_merge_datasets

    has_args = bool(args.src or args.output)

    if not has_args:
        # 纯交互模式
        print("合并多个不同类别的 YOLO 数据集（类别取并集）\n")
        dataset_dirs = _prompt_dataset_dirs()
        if not dataset_dirs:
            return

        default_output = _default_merged_output(dataset_dirs[0])
        output = _get_input_path(
            f"请输入输出路径 (留空使用 {default_output}): ",
            default_output
        )
    else:
        # 参数模式
        if not args.src:
            print("错误: 参数模式需要通过 -src 提供至少一个数据集目录")
            print("  示例: dstool merge-datasets -src ./cat_set ./dog_set "
                  "-output ./merged")
            return

        dataset_dirs = [path for group in args.src for path in group
                        if str(path).strip()]
        if not dataset_dirs:
            print("错误: -src 不能为空")
            return

        if args.output:
            output = _absolute_path(args.output)
        else:
            output = _default_merged_output(dataset_dirs[0])

    print(f"\n输出路径: {output}\n")
    result = convert_merge_datasets(dataset_dirs, output)
    if result.get("error"):
        return

    print(f"  合并类别 ({len(result['classes'])} 类): "
          f"{', '.join(result['classes']) if result['classes'] else '无'}")
    if result["unlabeled"]:
        print(f"  无标注图片: {result['unlabeled']} 张")
    if result["orphan_labels"]:
        print(f"  孤立标注（无对应图片，未复制）: "
              f"{result['orphan_labels']} 个")
    if result["invalid_label_lines"]:
        print(f"  跳过无法解析的标注行: {result['invalid_label_lines']} 行")
    if result["merge_map"]:
        print(f"  合并映射表: {result['merge_map']}")


def _cmd_rename_yolo(args):
    """rename-yolo 命令处理"""
    from dstool.converters.rename_yolo import convert_rename_yolo, sanitize_prefix

    has_args = bool(args.src or args.prefix or args.output or args.inplace)
    output_suffix = "_renamed"

    if not has_args:
        # 纯交互模式
        print("重命名 YOLO 数据集（图片与标注同步重命名）\n")
        print("请选择操作方式:")
        print("  [1] 复制到新目录（保留原数据集）")
        print("  [2] 原地重命名（直接修改原数据集）")
        mode = read_input("请选择 (1/2，留空使用 1): ").strip()
        inplace = mode == "2"

        src_dir = _get_input_path("请输入数据集路径 (留空使用当前目录): ", os.getcwd())

        prefix = ""
        while not prefix:
            prefix = sanitize_prefix(read_input("请输入新文件名前缀 (如 six-axis): "))
            if not prefix:
                print("  前缀不能为空且不能只包含非法字符，请重新输入")

        if inplace:
            output_dir = None
        else:
            default_output = os.path.join(
                os.path.dirname(src_dir),
                os.path.basename(src_dir) + output_suffix
            )
            output_dir = _get_input_path(
                f"请输入输出路径 (留空使用 {default_output}): ",
                default_output
            )

        start = _get_int("请输入起始序号 (留空使用 1): ", 1)
        digits = _get_int("请输入序号位数 (留空使用 4): ", 4)
    else:
        # 参数模式
        if not args.src or not args.prefix:
            print("错误: 参数模式需要同时提供 -src 和 -prefix")
            print("  示例: dstool rename-yolo -src ./dataset -prefix six-axis -inplace")
            return
        if args.output and args.inplace:
            print("错误: -output 与 -inplace 不能同时使用")
            return

        src_dir = _absolute_path(args.src)
        prefix = sanitize_prefix(args.prefix)
        inplace = bool(args.inplace)
        if inplace:
            output_dir = None
        elif args.output:
            output_dir = _absolute_path(args.output)
        else:
            output_dir = os.path.join(
                os.path.dirname(src_dir),
                os.path.basename(src_dir) + output_suffix
            )
        start = args.start if args.start is not None else 1
        digits = args.digits if args.digits is not None else 4
        if start < 1 or digits < 1:
            print("错误: -start 与 -digits 需为正整数")
            return

    if not prefix:
        print("错误: 前缀为空或只包含非法字符")
        return

    print(f"\n源路径:   {src_dir}")
    print(f"操作方式: {'原地重命名' if inplace else '复制到新目录'}")
    if output_dir:
        print(f"输出路径: {output_dir}")
    print(f"命名规则: {prefix}_<分集>_<序号>   起始序号 {start}, {digits} 位\n")

    result = convert_rename_yolo(
        src_dir, prefix,
        output_dir=output_dir, inplace=inplace, start=start, digits=digits
    )

    if result["total_images"] == 0:
        return

    for split_name, s in result["splits"].items():
        print(f"  [{split_name}] {s['images']} 张图片, {s['labels']} 个标注")

    print(f"\n[OK] 重命名完成！共 {result['total_images']} 张图片, "
          f"{result['total_labels']} 个标注")
    if result["output_dir"]:
        print(f"  输出目录: {result['output_dir']}")
    if result["overwritten"]:
        print(f"  覆盖了 {result['overwritten']} 个同名文件")
    if result["updated_lists"]:
        print(f"  同步更新了 {len(result['updated_lists'])} 个图片清单:")
        for path in result["updated_lists"]:
            print(f"    {path}")
    if result["map_file"]:
        print(f"  重命名映射表: {result['map_file']}")
    if result["orphan_labels"]:
        print(f"  提示: {result['orphan_labels']} 个标注没有对应图片，已保持原名")


def _cmd_crop_dataset(args):
    """crop-dataset 命令处理"""
    from dstool.converters.crop_dataset import (
        DEFAULT_SIZE, convert_crop_dataset, parse_size,
    )
    from dstool.converters.rename_yolo import sanitize_prefix

    has_args = bool(args.src or args.output or args.prefix)
    output_suffix = "_cropped"

    if not has_args:
        # 纯交互模式
        print("按目标裁剪数据集（YOLO / VOC，每个目标生成一张小图）\n")
        src_dir = _get_input_path("请输入数据集路径 (留空使用当前目录): ", os.getcwd())

        default_output = os.path.join(
            os.path.dirname(src_dir),
            os.path.basename(src_dir) + output_suffix
        )
        output_dir = _get_input_path(
            f"请输入输出路径 (留空使用 {default_output}): ",
            default_output
        )

        prefix = ""
        while not prefix:
            prefix = sanitize_prefix(read_input("请输入新文件名前缀 (如 six-axis): "))
            if not prefix:
                print("  前缀不能为空且不能只包含非法字符，请重新输入")

        size = _get_size(f"请输入裁剪尺寸，留空使用 {DEFAULT_SIZE}x{DEFAULT_SIZE}，"
                         f"也可输入 640x480: ", DEFAULT_SIZE)
        start = _get_int("请输入起始序号 (留空使用 1): ", 1)
        digits = _get_int("请输入序号位数 (留空使用 4): ", 4)
        visualizations = read_input(
            "是否生成可视化图? [1] 是  [2] 否 (留空使用 1): "
        ).strip() != "2"
        quality = 95
        ext = "jpg"
        limit = 0
        comparisons = visualizations
    else:
        # 参数模式
        if not args.src or not args.prefix:
            print("错误: 参数模式需要同时提供 -src 和 -prefix")
            print("  示例: dstool crop-dataset -src ./dataset -prefix six-axis -output ./cropped")
            return

        src_dir = _absolute_path(args.src)
        output_dir = _absolute_path(args.output) if args.output else os.path.join(
            os.path.dirname(src_dir),
            os.path.basename(src_dir) + output_suffix
        )
        prefix = args.prefix
        size = args.size if args.size else DEFAULT_SIZE
        start = args.start if args.start is not None else 1
        digits = args.digits if args.digits is not None else 4
        quality = args.quality if args.quality is not None else 95
        ext = args.ext if args.ext else "jpg"
        limit = args.limit if args.limit else 0
        visualizations = not args.no_viz
        comparisons = not args.no_compare

        if start < 1 or digits < 1 or limit < 0:
            print("错误: -start / -digits 需为正整数，-limit 不能为负")
            return
        if not 1 <= quality <= 100:
            print("错误: -quality 需要在 1~100 之间")
            return

    try:
        size_w, size_h = parse_size(size)
    except ValueError:
        print(f"错误: 无法识别的裁剪尺寸 '{size}'，请写成 512 或 640x480")
        return

    print(f"\n源路径:   {src_dir}")
    print(f"输出路径: {output_dir}")
    print(f"命名规则: {prefix}_<分集>_<序号>   起始序号 {start}, {digits} 位")
    print(f"裁剪窗口: {size_w}x{size_h}\n")

    result = convert_crop_dataset(
        src_dir, prefix, output_dir=output_dir, size=size, start=start,
        digits=digits, quality=quality, ext=ext,
        visualizations=visualizations, comparisons=comparisons, limit=limit
    )

    if result["total_crops"] == 0:
        return

    print(f"\n数据集格式: {result['format'].upper()}")
    for split_name, stats in result["splits"].items():
        print(f"  [{split_name}] 原图 {stats['images']} 张 → 裁剪图 {stats['crops']} 张, "
              f"标注框 {stats['boxes']} 个")

    print(f"\n[OK] 裁剪完成！共生成 {result['total_crops']} 张 "
          f"{result['size_w']}x{result['size_h']} 小图"
          f"（来自 {result['total_images']} 张原图）")
    print(f"  输出目录: {result['output_dir']}")
    print(f"  标注框: 源 {sum(s['source_boxes'] for s in result['splits'].values())} 个"
          f" → 输出 {result['total_boxes']} 个"
          f"（切边 {result['clipped_boxes']}, 丢弃 {result['dropped_boxes']}, "
          f"无效 {result['invalid_boxes']}）")
    if result["clipped_anchors"]:
        print(f"  提示: {result['clipped_anchors']} 张裁剪图的参考目标比窗口大，已被切边")
    if result["anchor_lost"]:
        print(f"  提示: {result['anchor_lost']} 个目标在窗口内不可见，未出图")
    if result["bad_label_lines"]:
        print(f"  警告: 跳过 {result['bad_label_lines']} 行无法解析的标注")
    if result["size_mismatch"]:
        print(f"  警告: {result['size_mismatch']} 个 XML 记录的图片尺寸与实际不符，"
              f"已按实际尺寸处理")
    skipped = (result["skipped_small"] + result["skipped_no_label"]
               + result["skipped_empty_label"] + result["skipped_broken"])
    if skipped:
        print(f"  跳过: 尺寸不足 {result['skipped_small']}, "
              f"缺图或缺标注 {result['skipped_no_label']}, "
              f"无有效目标 {result['skipped_empty_label']}, "
              f"读取失败 {result['skipped_broken']}")
    if result["overwritten"]:
        print(f"  提示: 覆盖了 {result['overwritten']} 个同名文件")
    if result["visualizations"] or result["comparisons"]:
        print(f"  可视化: 标注图 {result['visualizations']} 张, "
              f"对比图 {result['comparisons']} 张")
    if result["crop_map"]:
        print(f"  裁剪映射表: {result['crop_map']}")


def main():
    """dstool 主入口"""
    parser = argparse.ArgumentParser(
        prog="dstool",
        description="数据集格式转换工具库 - 支持 LabelMe JSON、VOC XML、YOLO、像素掩码等格式互转",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
使用示例:
  dstool json2voc                       交互模式，按提示输入路径
  dstool json2voc -src ./labels -output ./VOCdevkit   参数模式
  dstool json2yolo -src ./labels -output ./yolo_data
  dstool VOC2yolo -src ./VOCdevkit -output ./yolo_data
  dstool json2mask -src ./labels -output ./masks
  dstool merge-yolo -train ./train_set -val ./val_set -test ./test_set -output ./full_yolo
  dstool merge-voc  -train ./train_voc -val ./val_voc -test ./test_voc -output ./full_voc
  dstool merge-datasets -src ./cat_set ./dog_set ./bird_set -output ./merged
  dstool rename-yolo -src ./full_yolo -prefix six-axis -inplace
  dstool crop-dataset -src ./full_yolo -prefix six-axis -output ./cropped
        """),
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # ---- json2voc / json2VOC ----
    p_json2voc = subparsers.add_parser(
        "json2voc", aliases=["json2VOC"],
        help="将 LabelMe JSON 标注转换为 VOC XML 格式",
        description="将 LabelMe 格式的 JSON 标注文件转换为 Pascal VOC 格式的 XML 标注文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  dstool json2voc\n  dstool json2voc -src ./labels -output ./VOCdevkit",
    )
    p_json2voc.add_argument("-src", type=str, help="包含 JSON 文件的源目录路径")
    p_json2voc.add_argument("-output", type=str, help="输出目录路径")

    # ---- json2yolo ----
    p_json2yolo = subparsers.add_parser(
        "json2yolo",
        help="将 LabelMe JSON 标注转换为 YOLO 格式",
        description="将 LabelMe 格式的 JSON 标注文件转换为 YOLO 格式的 txt 标注文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  dstool json2yolo\n  dstool json2yolo -src ./labels -output ./YOLO_dataset",
    )
    p_json2yolo.add_argument("-src", type=str, help="包含 JSON 文件的源目录路径")
    p_json2yolo.add_argument("-output", type=str, help="输出目录路径")
    split_group = p_json2yolo.add_mutually_exclusive_group()
    split_group.add_argument("--split", "-split", action="store_true", default=None,
                             help="自动划分训练集和验证集（默认 8:2）")
    split_group.add_argument("--no-split", "-no-split", action="store_false", dest="split",
                             help="仅转换，不划分（命令行模式默认行为）")
    p_json2yolo.add_argument("--ratios", "-ratios", "--ratio", "-ratio", nargs="+",
                             metavar="RATIO",
                             help="指定比例即开启划分，例如 7:3、7:2:1 或 0.7 0.2 0.1")
    p_json2yolo.add_argument("--seed", "-seed", type=int, default=42,
                             help="随机种子（默认 42），用于复现相同划分")

    # ---- voc2yolo / VOC2yolo ----
    p_voc2yolo = subparsers.add_parser(
        "voc2yolo", aliases=["VOC2yolo"],
        help="将 VOC XML 标注转换为 YOLO 格式",
        description="将 Pascal VOC 格式的 XML 标注文件转换为 YOLO 格式的 txt 标注文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  dstool voc2yolo\n  dstool VOC2yolo -src ./VOCdevkit -output ./YOLO_dataset",
    )
    p_voc2yolo.add_argument("-src", type=str, help="包含 XML 文件的目录路径（自动检测 VOC 目录结构）")
    p_voc2yolo.add_argument("-output", type=str, help="输出目录路径")

    # ---- json2mask ----
    p_json2mask = subparsers.add_parser(
        "json2mask",
        help="将 LabelMe JSON 标注转换为像素掩码",
        description="将 LabelMe 格式的 JSON 标注文件转换为像素级掩码图像（PNG格式）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  dstool json2mask\n  dstool json2mask -src ./labels -output ./masks",
    )
    p_json2mask.add_argument("-src", type=str, help="包含 JSON 文件的源目录路径")
    p_json2mask.add_argument("-output", type=str, help="输出目录路径")

    # ---- merge-yolo ----
    p_merge_yolo = subparsers.add_parser(
        "merge-yolo",
        help="合并训练/验证/测试集为完整 YOLO 数据集",
        description="将多个独立的 YOLO 数据集合并为一个按训练/验证/测试分层的完整数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  dstool merge-yolo\n  dstool merge-yolo -train ./train_set -val ./val_set -test ./test_set -output ./full_dataset",
    )
    p_merge_yolo.add_argument("-train", type=str, help="训练集目录路径（YOLO 格式）")
    p_merge_yolo.add_argument("-val", type=str, help="验证集目录路径（YOLO 格式）")
    p_merge_yolo.add_argument("-test", type=str, help="测试集目录路径（YOLO 格式）")
    p_merge_yolo.add_argument("-output", type=str, help="输出目录路径")

    # ---- merge-voc ----
    p_merge_voc = subparsers.add_parser(
        "merge-voc",
        help="合并训练/验证/测试集为完整 VOC 数据集",
        description="将多个独立的 VOC 数据集合并为一个按训练/验证/测试分层的完整数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  dstool merge-voc\n  dstool merge-voc -train ./train_set -val ./val_set -test ./test_set -output ./full_voc",
    )
    p_merge_voc.add_argument("-train", type=str, help="训练集目录路径（VOC 格式）")
    p_merge_voc.add_argument("-val", type=str, help="验证集目录路径（VOC 格式）")
    p_merge_voc.add_argument("-test", type=str, help="测试集目录路径（VOC 格式）")
    p_merge_voc.add_argument("-output", type=str, help="输出目录路径")

    # ---- merge-datasets ----
    p_merge_ds = subparsers.add_parser(
        "merge-datasets",
        help="合并多个不同类别的 YOLO 数据集为一个多类别数据集",
        description="将多个独立 YOLO 数据集按类别并集合并：同名类别映射到同一个 class_id，"
                    "不同名类别依次分配新的 class_id；图片重名时自动加数据集前缀。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
        示例:
          dstool merge-datasets
          dstool merge-datasets -src ./cat_set ./dog_set -output ./merged
          dstool merge-datasets -src ./cat_set -src ./dog_set -output ./merged
        """),
    )
    p_merge_ds.add_argument(
        "-src", nargs="+", action="append", type=str,
        help="要合并的 YOLO 数据集目录，可提供多个（可重复 -src）",
    )
    p_merge_ds.add_argument("-output", type=str, help="输出目录路径")

    # ---- rename-yolo ----
    p_rename_yolo = subparsers.add_parser(
        "rename-yolo",
        help="按顺序重命名 YOLO 数据集中的图片与标注文件",
        description="将 YOLO 数据集中的图片与同名标注文件按顺序重新编号，"
                    "命名格式为 {前缀}_{分集}_{序号}，如 six-axis_train_0001.jpg",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
        示例:
          dstool rename-yolo
          dstool rename-yolo -src ./dataset -prefix six-axis -inplace
          dstool rename-yolo -src ./dataset -prefix six-axis -output ./dataset_new
          dstool rename-yolo -src ./dataset -prefix six-axis -inplace -start 1 -digits 6
        """),
    )
    p_rename_yolo.add_argument("-src", type=str, help="YOLO 数据集根目录（含 images/、labels/）")
    p_rename_yolo.add_argument("-prefix", type=str,
                               help="新文件名前缀，如 six-axis（参数模式下必填）")
    p_rename_yolo.add_argument("-output", type=str,
                               help="输出目录；省略时默认在源目录同级创建 <源目录名>_renamed")
    p_rename_yolo.add_argument("-inplace", action="store_true",
                               help="原地重命名，直接修改原数据集（与 -output 互斥）")
    p_rename_yolo.add_argument("-start", type=int, help="每个分集的起始序号（默认 1）")
    p_rename_yolo.add_argument("-digits", type=int, help="序号位数，不足补零（默认 4）")

    # ---- crop-dataset ----
    p_crop = subparsers.add_parser(
        "crop-dataset", aliases=["crop"],
        help="按目标裁剪数据集为固定尺寸小图（YOLO / VOC）",
        description="把数据集中的每个目标裁剪成一张固定尺寸的小图，"
                    "标注框同步变换，并生成可视化图片与对比图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
        示例:
          dstool crop-dataset
          dstool crop-dataset -src ./dataset -prefix six-axis -output ./cropped
          dstool crop-dataset -src ./dataset -prefix six-axis -size 640 -quality 95
          dstool crop-dataset -src ./dataset -prefix six-axis -no-compare
        """),
    )
    p_crop.add_argument("-src", type=str, help="数据集根目录（YOLO 或 VOC，自动识别）")
    p_crop.add_argument("-prefix", type=str,
                        help="输出文件名前缀，如 six-axis（参数模式下必填）")
    p_crop.add_argument("-output", type=str,
                        help="输出目录；省略时默认在源目录同级创建 <源目录名>_cropped")
    p_crop.add_argument("-size", type=str,
                        help="裁剪窗口尺寸，512 或 640x480（默认 512，可非正方形）")
    p_crop.add_argument("-start", type=int, help="每个分集的起始序号（默认 1）")
    p_crop.add_argument("-digits", type=int, help="序号位数，不足补零（默认 4）")
    p_crop.add_argument("-quality", type=int, help="输出 JPEG 质量 1-100（默认 95）")
    p_crop.add_argument("-ext", type=str, choices=["jpg", "jpeg", "png"],
                        help="输出图片格式（默认 jpg）")
    p_crop.add_argument("-limit", type=int, help="每个分集只处理前 N 张原图（默认不限）")
    p_crop.add_argument("-no-viz", action="store_true", help="不生成标注可视化图")
    p_crop.add_argument("-no-compare", action="store_true", help="不生成原图/裁剪对比图")

    # 解析参数
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    # 路由到对应的处理函数
    # 注意: argparse 会把 args.command 设成用户实际输入的别名原文，
    # 因此别名也必须在这里登记，否则会静默打印帮助
    handlers = {
        "json2voc": _cmd_json2voc,
        "json2VOC": _cmd_json2voc,
        "json2yolo": _cmd_json2yolo,
        "voc2yolo": _cmd_voc2yolo,
        "VOC2yolo": _cmd_voc2yolo,
        "json2mask": _cmd_json2mask,
        "merge-yolo": _cmd_merge_yolo,
        "merge-voc": _cmd_merge_voc,
        "merge-datasets": _cmd_merge_datasets,
        "rename-yolo": _cmd_rename_yolo,
        "crop-dataset": _cmd_crop_dataset,
        "crop": _cmd_crop_dataset,
    }

    handler = handlers.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
