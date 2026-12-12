# dstool — 数据集格式转换工具库

**dstool** 是一个轻量级的 Python 命令行工具，用于在不同标注格式之间转换计算机视觉数据集。

支持的标注形状：矩形框（rectangle）、多边形（polygon）、圆形（circle）  
支持的格式转换：

```
LabelMe JSON  ──→  Pascal VOC XML   (json2voc)
LabelMe JSON  ──→  YOLO txt         (json2yolo)
Pascal VOC    ──→  YOLO txt         (voc2yolo)
LabelMe JSON  ──→  Pixel Mask PNG   (json2mask)
```

支持的数据集操作：

```
多分集合并    ──→  完整 YOLO 数据集  (merge-yolo)
多分集合并    ──→  完整 VOC 数据集   (merge-voc)
多类别数据集合并 ──→  多类别 YOLO 数据集 (merge-datasets)
YOLO 数据集重命名（图片 + 标注同步）  (rename-yolo)
按目标裁剪数据集为统一尺寸小图       (crop-dataset)
```

---

## 目录

- [安装](#安装)
- [快速开始](#快速开始)
- [命令详解](#命令详解)
  - [dstool json2voc](#dstool-json2voc)
  - [dstool json2yolo](#dstool-json2yolo)
  - [dstool voc2yolo](#dstool-voc2yolo)
  - [dstool json2mask](#dstool-json2mask)
  - [dstool merge-yolo](#dstool-merge-yolo)
  - [dstool merge-voc](#dstool-merge-voc)
  - [dstool merge-datasets](#dstool-merge-datasets)
  - [dstool rename-yolo](#dstool-rename-yolo)
  - [dstool crop-dataset](#dstool-crop-dataset)
- [LabelMe JSON 输入格式](#labelme-json-输入格式)
- [输出格式说明](#输出格式说明)
- [使用场景示例](#使用场景示例)
- [依赖](#依赖)
- [常见问题](#常见问题)
- [License](#license)

---

## 安装

### 环境要求

- Python >= 3.8
- 支持 Windows / Linux / macOS
- 支持 Python 虚拟环境、Anaconda/Miniconda 环境

---

### 方式一：从 GitHub 安装（推荐）

**直接安装（无需手动 clone）：**

```bash
pip install git+https://github.com/zhiming040518/dataset-convert-tool.git
```

**从 GitHub clone 后本地安装：**

```bash
git clone https://github.com/zhiming040518/dataset-convert-tool.git
cd dataset-convert-tool
pip install .
```

---

### 方式二：本地目录安装

已有项目文件夹时：

```bash
pip install /path/to/dstool/
# 或进入目录后
cd dstool
pip install .
```

---

### 方式三：开发模式安装

适合需要修改源码或参与开发的场景，修改代码后即时生效无需重新安装：

```bash
git clone https://github.com/zhiming040518/dataset-convert-tool.git
cd dataset-convert-tool
pip install -e .
```

---

以上所有方式都会**自动安装依赖**：`opencv-python`、`pillow`、`numpy`、`tqdm`、`prompt-toolkit`。更新本地源码后请重新执行 `pip install -e .`，以安装新增的输入编辑依赖。

---

## 快速开始

### 查看帮助

```bash
dstool -h                 # 查看所有可用命令
dstool json2voc -h        # 查看某个命令的详细帮助
```

### 基本用法

dstool 支持两种使用方式：**交互模式**（无参数，按提示操作）和**命令行模式**（直接传参）。

交互提示支持 **←/→ 移动光标、Home/End 跳到行首/行尾、↑/↓ 调用本次运行的历史输入**；路径输入还支持 **Tab 补全**。支持中文、空格、拖入或粘贴的带引号路径，以及 `~` 家目录。历史仅保存在内存中。使用管道或重定向输入时自动使用普通逐行输入。

```bash
# 命令行模式（推荐自动化脚本使用）
dstool json2voc  -src ./labels   -output ./VOCdevkit
dstool json2yolo -src ./labels   -output ./YOLO_dataset
dstool voc2yolo  -src ./VOC2007  -output ./YOLO_dataset
dstool json2mask -src ./labels   -output ./masks
dstool merge-yolo -train ./train_set -val ./val_set -test ./test_set -output ./full_yolo
dstool merge-voc  -train ./train_voc -val ./val_voc -test ./test_voc -output ./full_voc
dstool merge-datasets -src ./cat_set ./dog_set ./bird_set -output ./merged
dstool rename-yolo -src ./full_yolo -prefix six-axis -inplace

# 交互模式（适合不熟悉命令行的用户）
dstool json2voc
# > 请输入包含JSON文件的路径 (留空使用当前目录):
# > 请输入输出路径 (留空使用当前目录\VOCdevkit):
```

---

## 命令详解

### dstool json2voc

将 LabelMe 格式的 JSON 标注文件转换为 Pascal VOC 格式的 XML 标注文件。

```bash
dstool json2voc -src ./json_labels -output ./VOCdevkit
# 别名
dstool json2VOC -src ./json_labels -output ./VOCdevkit
```

**转换逻辑**：

| Shape 类型 | 处理方式 |
|-----------|---------|
| `rectangle` | 取两对角点作为 bbox |
| `polygon` | 取多边形所有顶点的 min/max x, y 作为 bbox |
| `circle` | 取圆心 ± 半径作为 bbox |

**输出结构**：

```
VOCdevkit/
├── Annotations/          # XML 标注文件，每张图片一个 .xml
├── JPEGImages/           # 从源目录复制的图片（如果存在）
└── ImageSets/
    └── Main/
        └── train.txt     # 所有图片文件名列表（不含后缀）
```

**生成的 XML 示例**：

```xml
<annotation>
  <folder>VOC2007</folder>
  <filename>image001.jpg</filename>
  <size>
    <width>1920</width>
    <height>1080</height>
    <depth>3</depth>
  </size>
  <object>
    <name>person</name>
    <difficult>0</difficult>
    <bndbox>
      <xmin>100</xmin>
      <ymin>200</ymin>
      <xmax>300</xmax>
      <ymax>500</ymax>
    </bndbox>
  </object>
</annotation>
```

**终端输出示例**：

```
源路径:   /home/user/labels
输出路径: /home/user/VOCdevkit

找到 150 个 JSON 文件
转换 JSON→VOC: 100%|██████████| 150/150 [00:02<00:00]
  复制了 120 张图片到 /home/user/VOCdevkit/JPEGImages

[OK] 转换完成！数据集已保存至: /home/user/VOCdevkit
  共处理 150 个JSON文件，3246 个标注对象
  类别: bicycle, car, dog, person
```

---

### dstool json2yolo

将 LabelMe 格式的 JSON 标注文件转换为 YOLO 格式的 txt 标注文件。

```bash
# 只转换，保持原来的平铺结构（参数模式默认不划分）
dstool json2yolo -src ./json_labels -output ./YOLO_dataset
dstool json2yolo -src ./json_labels -output ./YOLO_dataset --no-split

# 自动划分训练集和验证集，默认 8:2
dstool json2yolo -src ./json_labels -output ./YOLO_split --split

# 自定义训练集和验证集比例，指定比例即开启划分
dstool json2yolo -src ./json_labels -output ./YOLO_73 --ratio 7:3

# 需要独立测试集时提供第三份比例
dstool json2yolo -src ./json_labels -output ./YOLO_721 --ratios 7:2:1 --seed 42

# 提示行模式：输入路径后选择是否划分，直接回车默认不划分
dstool json2yolo
# > 请输入包含JSON文件的路径 ...
# > 请输入输出路径 ...
# > 是否自动划分数据集？[y/N] (回车不划分): y
# > 训练:验证[:测试] 比例 (留空使用 8:2，可输入 7:2:1): [回车]
```

| 参数 | 说明 |
|------|------|
| `--split` / `-split` | 开启划分，图片、标签和可视化图同步进入同一分集 |
| `--no-split` / `-no-split` | 关闭划分；与 `--split` 互斥 |
| `--ratio` / `--ratios` | 按训练、验证、可选测试的顺序输入。支持整数权重 `8:2`、`7：3`、`7 2 1` 或总和为 1 的小数 `0.8 0.2`、`0.8 0.1 0.1`。训练和验证比例必须大于 0。与 `--no-split` 互斥。 |
| `--seed N` | 随机种子，默认 `42`；相同输入和种子可复现划分 |

默认只转换，图片和标签直接放在 `images/` 和 `labels/` 下。命令行传入 `--split` 或指定比例才会划分。交互时直接回车或输入 `n` 会跳过比例提示。只有选择 `y` 后，在比例提示处回车才会使用 8:2。旧脚本通过管道只传入两行路径时也不会划分。

默认需要至少 2 张有效图片，启用测试集时至少需要 3 张。程序采用最大余数法分配图片，并保证每个启用的分集至少有一张，小数据集的实际比例可能有偏差。程序按图片随机划分，连续视频帧可能进入不同分集。需要按视频隔离时，请先按视频分组。

**转换逻辑**：

- 自动收集所有类别并按字母排序，分配 class_id（0, 1, 2, ...）
- bbox 坐标归一化到 [0, 1] 范围
- 每张图片生成一个同名的 .txt 文件
- 保留空标注负样本，写出空 `.txt`；无效尺寸、损坏 JSON/图片、标注尺寸与外部图片尺寸不符会警告并跳过
- 递归输入中同名图片自动添加 `__2` 等后缀，标签同步改名，避免覆盖；多个 JSON 指向同一张图片时会报错，需先合并标注
- 未划分时兼容仅有标注的转换；划分时缺失图片的样本会警告并跳过，内嵌 `imageData` 图片也支持划分
- 输出需使用空目录，且不能与源目录相互包含，防止旧文件混入新划分

**归一化公式**：

```
cx = (xmin + xmax) / 2 / image_width
cy = (ymin + ymax) / 2 / image_height
w  = (xmax - xmin) / image_width
h  = (ymax - ymin) / image_height
```

**输出结构**：

```
YOLO_dataset/
├── images/               # 对应图片（如果存在）
├── labels/               # YOLO 标注文件，每张图片一个 .txt
├── visualizations/       # 标注可视化图
├── classes.txt           # 类别名称列表，一行一个
└── dataset.yaml          # YOLOv5/v8 训练配置文件
```

开启 `--split` 后默认生成以下结构。

```text
YOLO_split/
├── images/
│   ├── train/
│   └── val/
├── labels/               # 同样包含 train/val，与图片一一对应
├── visualizations/       # 同样按分集保存
├── classes.txt           # 所有分集共用同一类别编号
└── dataset.yaml          # train: images/train，val: images/val
```

只有第三份比例大于 0 时才会生成 `test/` 和 YAML 的 `test: images/test`。未划分时保留下面的兼容配置，`train` 与 `val` 都指向 `images`。正式训练和评估前请先划分，避免使用相同图片训练与验证。

**生成的 YOLO txt 示例** (`image001.txt`)：

```
0 0.166667 0.437500 0.166667 0.375000
1 0.366667 0.437500 0.066667 0.125000
```

每行格式：`class_id cx cy w h`（全部归一化到 0~1）

**生成的 dataset.yaml**：

```yaml
path: /home/user/YOLO_dataset
train: images
val: images

nc: 4
names: ['bicycle', 'car', 'dog', 'person']
```

---

### dstool voc2yolo

将 Pascal VOC 格式的 XML 标注文件转换为 YOLO 格式的 txt 标注文件。

```bash
dstool voc2yolo -src ./VOCdevkit -output ./YOLO_dataset
# 别名
dstool VOC2yolo -src ./VOCdevkit -output ./YOLO_dataset
```

**源目录查找策略**：

1. 优先在 `Annotations/` 子目录下查找 XML（VOC 标准结构）
2. 如果未找到，递归搜索整个源目录

这意味着你可以直接传入 VOC 根目录：

```bash
# 这两种写法效果相同（如果 VOCdevkit 下有 Annotations/ 目录）
dstool voc2yolo -src ./VOCdevkit -output ./yolo
dstool voc2yolo -src ./VOCdevkit/Annotations -output ./yolo
```

---

### dstool json2mask

将 LabelMe 格式的 JSON 标注文件转换为像素级二值掩码图像（PNG 格式）。

```bash
dstool json2mask -src ./json_labels -output ./masks
```

**转换逻辑**：

- 每个标注形状绘制为白色（255）填充区域
- 同一类别的不同实例合并到同一张掩码
- 输出为 8-bit 灰度 PNG，背景黑色（0），前景白色（255）

| Shape 类型 | 绘制方式 |
|-----------|---------|
| `rectangle` | 实心矩形填充 |
| `polygon` | 多边形顶点围成的区域填充 |
| `circle` | 圆形/椭圆填充 |

**输出结构**：

```
masks/
├── image001_person.png       # image001 中 person 类别的掩码
├── image001_car.png          # image001 中 car 类别的掩码
├── image002_person.png
├── image002_bicycle.png
├── ...
└── label_colors.txt          # 类别颜色映射参考
```

**掩码文件命名规则**：`{图片名}_{类别名}.png`

---

### dstool merge-yolo

将多个独立的 YOLO 数据集（训练/验证/测试）合并为一个分层的完整 YOLO 数据集。

```bash
dstool merge-yolo -train ./train_set -val ./val_set -test ./test_set -output ./full_yolo
```

`-output` 参数可省略，默认按以下优先级确定输出路径：

1. 训练集所在目录 → 2. 验证集所在目录 → 3. 测试集所在目录 → 4. 当前工作目录

例如 `-train /data/train_set` 不指定 `-output` 时，默认输出到 `/data/merged_dataset/`。

**目录识别策略**：

每个输入数据集目录支持两种方式定位 `images/` 和 `labels/` 子文件夹：

1. **标准命名（优先）**：直接查找 `images/` 和 `labels/` 子目录
2. **智能检测（后备）**：当标准目录名不存在时，自动扫描数据集根目录下的所有子文件夹，按文件扩展名占比判断：
   - 图片扩展名（`.jpg` `.png` `.bmp` 等）占比 ≥ 30% → 图片目录
   - `.txt` 文件占比 ≥ 30% → 标注目录

检测到非标准目录时会打印 `[自动检测]` 提示。

**类别合并**：
- 优先读取各数据集的 `classes.txt`
- 如果没有 `classes.txt`，自动从标注文件中推断类别
- 跨数据集合并时统一重新编号 class_id

**输出结构**：

```
full_yolo/
├── images/
│   ├── train/           # 训练集图片
│   ├── val/             # 验证集图片
│   └── test/            # 测试集图片
├── labels/
│   ├── train/           # 训练集标注
│   ├── val/             # 验证集标注
│   └── test/            # 测试集标注
├── classes.txt          # 合并后的所有类别
└── dataset.yaml         # YOLO 训练配置文件
```

**终端输出示例**：

```
合并类别 (4 类): bicycle, car, dog, person
  [train] 150 张图片, 150 个标注
  [val] 30 张图片, 30 个标注
  [test] 20 张图片, 20 个标注

[OK] 合并完成！数据集已保存至: /home/user/full_yolo
```

---

### dstool merge-voc

将多个独立的 VOC 数据集（训练/验证/测试）合并为一个分层的完整 VOC 数据集。

```bash
dstool merge-voc -train ./train_voc -val ./val_voc -test ./test_voc -output ./full_voc
```

`-output` 参数可省略，默认按以下优先级确定输出路径：

1. 训练集所在目录 → 2. 验证集所在目录 → 3. 测试集所在目录 → 4. 当前工作目录

例如 `-train /data/train_voc` 不指定 `-output` 时，默认输出到 `/data/merged_VOC/`。

**目录识别策略**：

每个输入数据集目录支持两种方式定位 `Annotations/` 和 `JPEGImages/` 子文件夹：

1. **标准命名（优先）**：直接查找 `Annotations/` 和 `JPEGImages/` 子目录
2. **智能检测（后备）**：当标准目录名不存在时，自动扫描数据集根目录下的所有子文件夹，按文件扩展名占比判断：
   - 图片扩展名占比 ≥ 30% → 图片目录
   - `.xml` 文件占比 ≥ 30% → 标注目录

检测到非标准目录时会打印 `[自动检测]` 提示。

**输出结构**：

```
full_voc/
├── Annotations/         # 所有 XML 标注文件
├── JPEGImages/          # 所有图片文件
└── ImageSets/
    └── Main/
        ├── train.txt    # 训练集文件名列表
        ├── val.txt      # 验证集文件名列表
        ├── test.txt     # 测试集文件名列表
        └── all.txt      # 全集文件名列表，保持 train.txt 只含训练集
```

不同分集中出现同名文件时，会为后来者添加 `val_` / `test_` 等分集前缀，并同步图片名、XML 文件名及 XML 内的图片引用，避免覆盖和分集混用。

**终端输出示例**：

```
  [train] 150 个 XML, 150 张图片
  [val] 30 个 XML, 30 张图片
  [test] 20 个 XML, 20 张图片

[OK] 合并完成！数据集已保存至: /home/user/full_voc
```

---

### dstool merge-datasets

将**多个类别不同**的 YOLO 数据集合并为一个多类别数据集（仅支持 YOLO 格式）。

与 `merge-yolo`（合并同一数据集的 train/val/test 分集）不同，本命令做的是**类别并集**：

- 同名类别映射到同一个输出 class_id，例如两个数据集都有 `person`，合并后仍是同一类；
- 不同名类别统一重新编号，输出 `classes.txt` 按名称排序；
- 每个数据集自己的 train/val/test 分集保留，没有分集结构的数据集归入 `train`；
- 同一分集内图片主干名冲突时，后来者改名为 `<数据集名>_<原名>`，标注文件同步改名并重映射 class_id。

```bash
# 参数模式
dstool merge-datasets -src ./cat_set ./dog_set ./bird_set -output ./merged

# 也可以重复 -src
dstool merge-datasets -src ./cat_set -src ./dog_set -output ./merged

# 无参数进入交互模式
dstool merge-datasets
```

交互模式下按提示逐个输入数据集路径（可一行输入多个，用英文逗号分隔），留空结束，再输入输出路径。

**类别来源**（按优先级）：

1. 数据集根目录的 `classes.txt`
2. `data.yaml` / `dataset.yaml` 中的 `names` 字段（支持 `- cat` 列表与 `0: cat` 映射）
3. 从标注文件推断，并生成 `<数据集名>__class_<id>`

缺少类别名时会生成带数据集前缀的名字，避免把两个数据集的 `class_0` 误当成同一类；建议为每个数据集补齐 `classes.txt`。

**图片重名处理**：

同一输出分集内，图片按主干名（不含扩展名，忽略大小写）判重。第一个保留原名，后来者加数据集前缀；若仍冲突则继续加 `_2`、`_3`。标注 txt 与图片同名，冲突时一起改名，保证图片与标注一一对应。

**分集识别**：

支持 `images/train`、`train/images` 与单层 `images/` 三种结构。`valid` / `validation` 归入 `val`，`testing` 归入 `test`；其他分集名原样保留（`dataset.yaml` 中以注释提示，Ultralytics 不会自动识别）。

**输出结构**：

```
merged/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── classes.txt          # 合并后的全部类别
├── dataset.yaml         # YOLO 配置文件（nc / names）
└── merge_map.txt        # 类别映射、重命名与统计
```

输出目录必须不存在或为空，避免旧文件混入训练数据。

**终端输出示例**：

```
  [cat_set] 120 张图片, 类别来源: classes.txt
  [dog_set] 80 张图片, 类别来源: classes.txt
合并类别 (2 类): cat, dog

开始复制 200 张图片 ...
  [train] 170 张图片, 170 个标注, 3 个重命名
  [val] 30 张图片, 30 个标注

[OK] 合并完成！数据集已保存至: /home/user/merged
```

---

### dstool rename-yolo

把 YOLO 数据集中的图片按顺序重新编号，**同名的标注 txt 会一起改名**，训练集、验证集、测试集分别编号，命名格式为 `{前缀}_{分集}_{序号}`：

```
six-axis_train_0001.jpg     ← 训练集
six-axis_train_0002.jpg
six-axis_val_0001.jpg       ← 验证集独立从 0001 开始
six-axis_val_0002.jpg
```

分集名插在前缀与序号之间，因此不同分集之间不会出现同名文件，之后合并数据集也不会冲突。

```bash
# 原地重命名（直接修改原数据集）
dstool rename-yolo -src ./full_yolo -prefix six-axis -inplace

# 复制到新目录（原数据集不动）
dstool rename-yolo -src ./full_yolo -prefix six-axis -output ./full_yolo_new

# 交互模式
dstool rename-yolo
```

**参数**：

| 参数 | 说明 |
|------|------|
| `-src` | YOLO 数据集根目录，参数模式下必填 |
| `-prefix` | 新文件名前缀（如 `six-axis`），参数模式下必填 |
| `-output` | 输出目录，省略时默认在源目录同级创建 `<源目录名>_renamed` |
| `-inplace` | 原地重命名，直接修改原数据集（与 `-output` 互斥） |
| `-start` | 每个分集的起始序号，默认 `1` |
| `-digits` | 序号位数，不足补零，默认 `4`；序号超出时自动加宽 |

**支持的目录结构**（自动识别）：

| 结构 | 示例 |
|------|------|
| 分集在 images 下（merge-yolo 输出） | `images/train/`、`labels/train/` |
| 分集在数据集下（Roboflow 风格） | `train/images/`、`train/labels/` |
| 单层结构 | `images/`、`labels/` |
| 文件直接放在根目录 | `xxx.jpg`、`xxx.txt` |
| 非标准目录名 | `photos/`、`txt_ann/`（按扩展名占比自动检测） |

没有对应标注的图片也会重命名（如纯推理集）；没有对应图片的标注会保持原名并统计提示。

**同步处理的文件**：

- `train.txt` / `val.txt` / `test.txt` / `ImageSets/Main/*.txt`：清单里指向本次重命名图片的行会更新为新文件名（只改写匹配到的行）
- 复制模式下 `classes.txt`、`dataset.yaml`、`data.yaml` 会一并复制，且 `dataset.yaml` 中的 `path` 会改写为新的数据集路径
- 输出目录中生成 `rename_map.txt` 记录 `旧文件名 -> 新文件名` 的映射，便于核对与回退

**安全机制**：

- 原地重命名采用「先改临时名、再改目标名」两阶段执行，避免新旧文件名相互占用；中途失败会自动回滚
- 若目标文件名已被计划外的文件占用，会**中止并列出冲突**（提示更换前缀），不会覆盖数据
- 用同一前缀重复执行是安全的（每个文件映射到自己，等于空操作）

**终端输出示例**：

```
源路径:   /home/user/full_yolo
操作方式: 原地重命名
命名规则: six-axis_<分集>_<序号>   起始序号 1, 4 位

开始原地重命名 10 个文件 ...
  [train] 3 张图片, 3 个标注
  [val] 2 张图片, 2 个标注

[OK] 重命名完成！共 5 张图片, 5 个标注
  同步更新了 2 个图片清单:
    /home/user/full_yolo/train.txt
    /home/user/full_yolo/val.txt
  重命名映射表: /home/user/full_yolo/rename_map.txt
```

---

### dstool crop-dataset

把数据集里的**每个目标裁成一张固定尺寸的小图**（默认 512x512，**支持非正方形**如 640x480），标注框同步变换，并生成可视化图片。

标注时图片往往很大（手机随手拍 4000x3000），目标只占其中一小块；直接整图缩到 512x512 会让目标小到看不清。这个命令按目标取窗口，让目标成为画面主体：

```
原图 1200x800                     裁剪结果 512x512
┌──────────────────────────┐      ┌──────────────┐
│                          │      │              │
│  ┌──┐                    │  ─►  │ ┌──┐         │  ← 窗口左边 = 0.25×(1200−512) = 172
│  │目标│                   │      │ │目标│        │     目标在窗口里仍是 (0.25, 0.5)
│  └──┘                    │      │ └──┘         │
│                          │      │              │
└──────────────────────────┘      └──────────────┘
```

**窗口定位规则（相对位置等比滑动）**：设目标框中心在原图中的相对位置为 `(rx, ry)`，则窗口左上角

```
ox = rx × (原图宽 − 窗口宽)        oy = ry × (原图高 − 窗口高)
```

于是目标中心在裁剪图中的相对位置**仍然是 `(rx, ry)`**，与原图完全一致：目标靠左时窗口贴左边缘，靠右时贴右边缘。

如果按上式定位会把**目标本身**切出窗口（目标贴着原图边缘时必然发生），窗口会在允许范围内滑动到「能让目标完整进框」且最接近上式的位置——即「有丢失就挪窗口，让相对位置尽量不变」。目标比窗口还大时无法两全，此时窗口对准目标中心，两侧对称切掉。

**一张原图有几个目标就裁几张**，所以数据集会变大（原图 1000 张、平均 3 个目标 → 约 3000 张）。也因此本命令只有「输出到新目录」一种模式，没有原地模式。

```bash
# 按目标裁剪（YOLO 或 VOC 自动识别），正方形
dstool crop-dataset -src ./full_yolo -prefix six-axis -output ./cropped

# 非正方形：宽x高
dstool crop-dataset -src ./full_yolo -prefix six-axis -output ./cropped -size 640x480

# 交互模式
dstool crop-dataset
# 别名
dstool crop -src ./full_yolo -prefix six-axis -output ./cropped
```

**参数**：

| 参数 | 说明 |
|------|------|
| `-src` | 数据集根目录（YOLO 或 VOC，自动识别），参数模式下必填 |
| `-prefix` | 输出文件名前缀（如 `six-axis`），参数模式下必填 |
| `-output` | 输出目录，省略时默认在源目录同级创建 `<源目录名>_cropped` |
| `-size` | 裁剪窗口尺寸：`512`（正方形）或 `640x480`（宽x高），默认 `512` |
| `-start` | 每个分集的起始序号，默认 `1` |
| `-digits` | 序号位数，不足补零，默认 `4`；超出自动加宽 |
| `-quality` | 输出 JPEG 质量 1-100，默认 `95` |
| `-ext` | 输出图片格式 `jpg` / `jpeg` / `png`，默认 `jpg` |
| `-limit` | 每个分集只处理前 N 张原图，先试跑用 |
| `-no-viz` | 不生成标注可视化图 |
| `-no-compare` | 不生成原图/裁剪对比图（大原图缩放较吃 CPU） |

**标签处理**：

- 每张裁剪图保留**窗口内所有可见目标**（不只是参考目标），避免把画面里看得见的目标漏标
- 被窗口切到的框**钳制成可见部分**后保留（YOLO/VOC 对截断目标的通行做法）
- 完全落在窗口外的框丢弃；源标注自身越界或退化的框剔除，都计入终端统计
- 没有标注的图片、标注为空的图片、装不下窗口的图片（任一边小于对应窗口边长）**跳过并报告**，一张都没裁出来时会列出具体跳过原因（不放大、不补边）
- 沿用各自格式约定：YOLO 写 `class_id cx cy w h`（6 位小数），VOC 写 `size` + `bndbox`（整数像素）；VOC XML 里记录的尺寸与实际不符时**以实际图片为准**并告警

**输出结构**（YOLO 输入，与 merge-yolo 产物同构，可直接喂 YOLOv8）：

```
cropped/
├── images/train/six-axis_train_0001.jpg     # 每个目标一张（默认 512x512）
├── labels/train/six-axis_train_0001.txt     # 同名标注，含窗口内可见目标
├── classes.txt
├── dataset.yaml                             # path/train/val/nc/names
├── visualizations/                          # 裁剪图 + 标注框
├── comparisons/                             # 原图（画出窗口位置）/ 裁剪结果 左右对比
└── crop_map.txt                             # 裁剪映射表
```

VOC 输入则输出 `JPEGImages/`、`Annotations/`、`ImageSets/Main/{train,val}.txt`（沿用 VOC 约定）。

**`crop_map.txt`** 记录每张裁剪图的来历，便于核查与复现：

```
# stem	src_image	ox	oy	size_w	size_h	anchor_index	anchor_line	anchor_label	boxes	dropped	clipped	src_w	src_h
six-axis_train_0001	scene.jpg	250	0	512	512	0	0	person	2	0	0	1200	800
```

**终端输出示例**：

```
数据集格式: YOLO
  [train] 原图 30 张 → 裁剪图 74 张, 标注框 168 个

[OK] 裁剪完成！共生成 74 张 512x512 小图（来自 30 张原图）
  输出目录: /home/user/cropped
  标注框: 源 45 个 → 输出 168 个（切边 12, 丢弃 23, 无效 0）
  提示: 2 张裁剪图的参考目标比窗口大，已被切边
  跳过: 尺寸不足 3, 缺图或缺标注 1, 无有效目标 0, 读取失败 0
  可视化: 标注图 74 张, 对比图 74 张
  裁剪映射表: /home/user/cropped/crop_map.txt
```

打开 `comparisons/` 里的对比图可以一眼看出窗口取得对不对：左边是原图，红框标出裁剪窗口的位置，右边是裁剪结果，两侧都画了标注框。

---

## LabelMe JSON 输入格式

dstool 接受标准的 **LabelMe** 标注格式。每个 JSON 文件对应一张图片的标注信息。

### 完整 JSON 结构

```json
{
  "version": "5.0.1",
  "flags": {},
  "shapes": [
    {
      "label": "person",
      "points": [[100, 200], [300, 500]],
      "group_id": null,
      "shape_type": "rectangle",
      "flags": {}
    },
    {
      "label": "car",
      "points": [[400, 300], [480, 320], [500, 400], [420, 420]],
      "group_id": null,
      "shape_type": "polygon",
      "flags": {}
    },
    {
      "label": "logo",
      "points": [[600, 400], [650, 400]],
      "group_id": null,
      "shape_type": "circle",
      "flags": {}
    }
  ],
  "imagePath": "scene_001.jpg",
  "imageData": null,
  "imageHeight": 800,
  "imageWidth": 1200
}
```

### 字段说明

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `version` | string | 否 | LabelMe 版本号 |
| `shapes` | array | **是** | 标注对象列表 |
| `shapes[].label` | string | **是** | 类别名称 |
| `shapes[].points` | array | **是** | 坐标点列表 `[[x,y], ...]` |
| `shapes[].shape_type` | string | **是** | 形状类型：`rectangle` / `polygon` / `circle` |
| `shapes[].group_id` | any | 否 | 实例分组 ID |
| `imagePath` | string | **是** | 对应的图片文件名 |
| `imageHeight` | number | **是** | 图片高度（像素） |
| `imageWidth` | number | **是** | 图片宽度（像素） |
| `imageData` | string | 否 | Base64 编码的图片数据（dstool 不处理此字段） |

### shape_type 详解

**rectangle（矩形框）**

由两个对角点定义，通常为左上角和右下角：

```json
{
  "label": "cat",
  "points": [[50, 80], [280, 320]],
  "shape_type": "rectangle"
}
```

**polygon（多边形）**

由 3 个或更多顶点围成的闭合区域：

```json
{
  "label": "building",
  "points": [[100, 200], [300, 180], [320, 400], [80, 420]],
  "shape_type": "polygon"
}
```
- 转 VOC/YOLO 时自动取外接矩形
- 转掩码时保留原始多边形形状

**circle（圆形）**

第一个点为中心点，第二个点确定半径：

```json
{
  "label": "ball",
  "points": [[500, 400], [560, 400]],
  "shape_type": "circle"
}
```
- 半径 = max(|x2-x1|, |y2-y1|)（取 x 和 y 方向偏差的较大值）

---

## 输出格式说明

### Pascal VOC 格式 (json2voc 输出)

```
VOCdevkit/
├── Annotations/
│   ├── image001.xml
│   ├── image002.xml
│   └── ...
├── JPEGImages/
│   ├── image001.jpg
│   ├── image002.jpg
│   └── ...
└── ImageSets/
    └── Main/
        └── train.txt    # 所有图片的文件名（不含后缀），每行一个
```

VOC XML 文件符合 Pascal VOC 2012 标准，可直接用于：

- Faster R-CNN、SSD、YOLO（需要先转换）等目标检测模型
- 标注工具（如 LabelImg）打开和编辑

### YOLO 格式 (json2yolo / voc2yolo 输出)

```
YOLO_dataset/
├── labels/
│   ├── image001.txt    # class_id cx cy w h（归一化）
│   └── ...
├── classes.txt         # 类别名称
└── dataset.yaml        # 训练配置
```

YOLO txt 标注文件可直接用于 YOLOv5、YOLOv8、YOLOv11 等模型的训练。

### 像素掩码格式 (json2mask 输出)

```
masks/
├── image001_person.png    # 8-bit 灰度 PNG
├── image001_car.png       # 0=背景, 255=前景
├── ...
└── label_colors.txt       # 类别 RGB 颜色参考
```

掩码为单通道 8-bit PNG 图像，可直接用于：

- 语义分割 / 实例分割模型训练（U-Net、Mask R-CNN 等）
- 在图像编辑软件中作为选区叠加查看

---

## 使用场景示例

### 场景 1：从 LabelMe 标注到 YOLO 训练

```bash
# 1. 用 LabelMe 标注完成后，导出 JSON 文件到 labels/ 目录
# 2. 将原始图片放到 images/ 目录

# 3. 转换标注
dstool json2yolo -src ./labels -output ./dataset

# 4. 手动将图片复制到 dataset/images/
cp ./images/* ./dataset/images/

# 5. 编辑 dataset.yaml 中的路径和训练参数
# 然后直接用 YOLOv8 训练：
# yolo train data=./dataset/dataset.yaml model=yolov8n.pt
```

### 场景 2：标注格式链式转换

```bash
# LabelMe JSON → VOC XML → YOLO
dstool json2voc  -src ./labels -output ./VOCdevkit
dstool voc2yolo   -src ./VOCdevkit -output ./yolo_final
```

### 场景 3：生成分割掩码

```bash
# 从多边形标注生成语义分割掩码
dstool json2mask -src ./polygon_labels -output ./seg_masks

# 掩码可用于训练 U-Net 等分割模型
```

### 场景 4：批量处理脚本

```bash
#!/bin/bash
# 批量处理多个数据集文件夹
for dataset in dataset_*; do
    echo "处理 $dataset ..."
    dstool json2yolo -src "./$dataset/json" -output "./${dataset}_yolo"
    dstool json2voc  -src "./$dataset/json" -output "./${dataset}_voc"
done
echo "全部完成！"
```

### 场景 5：合并多个不同类别的 YOLO 数据集

把分别标注了猫、狗、鸟的三个数据集合成一个多类别数据集：

```bash
dstool merge-datasets -src ./cat_set ./dog_set ./bird_set -output ./merged_multiclass
```

合并后 `merged_multiclass/classes.txt` 会包含全部类别，各数据集中编号不同的同名类别会自动对齐。如果三个数据集的图片都叫 `0001.jpg`，后来者会自动改名为 `dog_set_0001.jpg`、`bird_set_0001.jpg`，不会互相覆盖；`merge_map.txt` 里可以核对全部改名结果。

### 场景 6：合并多个 YOLO 数据集

```bash
# 将训练/验证/测试三个独立数据集合并为一个
dstool merge-yolo -train ./yolo_train -val ./yolo_val -test ./yolo_test -output ./yolo_full

# 标准命名目录直接识别，非标准目录自动智能检测
# 例如：目录结构为 photos/ 和 txt_ann/ 也能被自动识别
```

### 场景 7：合并多个 VOC 数据集

```bash
# 将多个 VOC 标注的子集合并
dstool merge-voc -train ./voc_part1 -val ./voc_part2 -test ./voc_part3 -output ./voc_full
```

### 场景 8：标注完成后统一重排图片编号

标注时图片名往往五花八门（手机导出、截图、爬取的乱码名），训练前统一重排成 `前缀_分集_序号`：

```bash
# 先合并成完整数据集，再原地重命名
dstool merge-yolo -train ./yolo_train -val ./yolo_val -test ./yolo_test -output ./full_yolo
dstool rename-yolo -src ./full_yolo -prefix six-axis -inplace

# 结果：full_yolo/images/train/six-axis_train_0001.jpg（标注同名同步）
```

重命名后 `rename_map.txt` 里保存了新旧文件名对照，需要回退时按表改回即可。

### 场景 9：把大图裁成统一小图训练

图片分辨率很高、目标只占一小块时，按目标裁剪能让目标成为画面主体：

```bash
# 先合并 + 重命名，再按目标裁剪成 512x512
dstool merge-yolo -train ./yolo_train -val ./yolo_val -test ./yolo_test -output ./full_yolo
dstool rename-yolo -src ./full_yolo -prefix six-axis -inplace
dstool crop-dataset -src ./full_yolo -prefix six-axis -output ./cropped

# 先小样本试跑，确认窗口取得对：
dstool crop-dataset -src ./full_yolo -prefix six-axis -output ./try -limit 20
# 然后看 comparisons/ 里的对比图核对窗口位置，满意再跑全量
```

---

## 依赖

| 包名 | 最低版本 | 用途 |
|------|---------|------|
| Python | 3.8 | 运行环境 |
| Pillow | 9.0.0 | 掩码图像绘制与保存 |
| numpy | 1.20.0 | 数组运算 |
| opencv-python | 4.5.0 | （预留）高级图像处理 |
| tqdm | 4.60.0 | 进度条显示 |

`pip install dstool/` 会自动安装所有 Python 依赖。

---

## 常见问题

### Q: 提示"未找到 JSON/XML 文件"？

检查源路径是否正确，注意 dstool 会**递归搜索**子目录中的所有文件。确保文件后缀名为 `.json` 或 `.xml`。

### Q: 为什么生成的 VOC XML 或 YOLO txt 中某些标注丢失了？

以下情况标注会被跳过：
- 缺少 `label` 字段或 `label` 为空
- `shape_type` 不是 `rectangle`/`polygon`/`circle`
- points 不足（rectangle 需要 ≥2 个点）
- 缺少 `imageHeight` 或 `imageWidth` 字段

### Q: 掩码图像中同一类别有多个实例，它们会分开吗？

默认情况下，同一图片中**同一类别**的所有实例会合并到**同一张**掩码中。如果需要实例级掩码（每个实例独立），目前请确保标注时不同实例使用不同的 `label`（如 `person_1`, `person_2`）。

### Q: json2voc 会复制图片吗？

会尝试复制，但依赖 JSON 中的 `imagePath` 字段能找到对应的图片文件。dstool 会在以下位置查找：

1. JSON 文件所在目录
2. 源目录根目录
3. JSON 中的 `imagePath` 的原始路径

如果图片不存在，不会影响 XML 的生成，只是 `JPEGImages/` 目录下没有图片。

### Q: Windows 终端输出乱码？

dstool 已内置编码兼容处理。如仍有乱码，请在终端中执行 `chcp 65001` 切换到 UTF-8 编码。

---

## License

MIT License

---

## 项目结构

```
dstool/
├── pyproject.toml
├── README.md
├── dstool/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py              # CLI 主入口
│   ├── utils.py             # 公共工具函数
│   └── converters/
│       ├── __init__.py
│       ├── json2voc.py      # LabelMe JSON → VOC XML
│       ├── json2yolo.py     # LabelMe JSON → YOLO txt
│       ├── voc2yolo.py      # VOC XML → YOLO txt
│       ├── json2mask.py     # LabelMe JSON → Pixel Mask PNG
│       ├── merge_yolo.py    # 合并 YOLO 数据集的 train/val/test 分集
│       ├── merge_voc.py     # 合并 VOC 数据集的 train/val/test 分集
│       ├── merge_datasets.py  # 合并多个不同类别的 YOLO 数据集（类别并集）
│       ├── rename_yolo.py   # YOLO 数据集重命名（图片 + 标注同步）
│       └── crop_dataset.py  # 按目标裁剪为统一尺寸（YOLO / VOC）
└── test_data/
    └── json_labels/         # 测试用 LabelMe JSON 示例
```
