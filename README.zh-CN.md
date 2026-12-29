# CT Pipeline · 从 YOLO 检测到三维表面重建

[English](README.md) · **简体中文**

输入一份 NIfTI 格式的 CT 和训练好的 YOLO 权重，就能逐层检测目标、跨层筛选候选框，进而生成分割掩膜并导出 STL。**更换检测器时只需换权重和匹配的输入配置。** 分割和三维重建代码可以继续使用。

命令行支持 Ultralytics 三通道、轴对齐框的 `detect` 权重（`.pt`），每次运行选择一个目标类别。可以只跑检测，也可以用框提示 SAM ViT-B，或再让 PointUNet 提供框内前景点。参考标注仅用于可选的评分。

```mermaid
flowchart LR
    CT["NIfTI CT"] --> P["强度窗、通道和图块"]
    P --> Y["YOLO"]
    Y --> F["可选复检与跨层筛选"]
    F --> B["逐层检测框"]
    B --> S["SAM ViT-B"]
    B --> U["可选 PointUNet"]
    U --> S
    S --> M["掩膜修正"]
    M --> N["NIfTI 掩膜"]
    M --> T["毫米坐标 STL"]
```

[无数据自检](#仓库自检) · [肾肿瘤案例](docs/architecture.md) · [数据与模型来源](NOTICE.md)

## 快速上手

在 Python 3.12 虚拟环境中，从仓库根目录运行。需自备 CT 和来源可信的本地权重。示例假设 `data/`、`models/`、`runs/` 与仓库同级。每次选择尚不存在的仓库外输出目录，默认使用 CPU。

```sh
python -m pip install -r requirements/inference.txt
python -m ct_pipeline --help
```

**1. 先检查检测器。** 查看 `volume_001/detections.json` 中的框，确认目标类别、坐标和方向。

```sh
python -m ct_pipeline --ct ../data/scan.nii.gz --weights ../models/best.pt --config configs/renal_yolo11.json --out ../runs/detection
```

**2. 接入分割与三维重建。** 只用框提示 SAM 时省略 `--point`。如果没有 SAM 权重，可以先使用上面的检测命令。

```sh
python -m ct_pipeline --ct ../data/scan.nii.gz --weights ../models/best.pt --config configs/renal_yolo11.json --sam ../models/sam_vit_b_01ec64.pth --point ../models/point_unet.pt --out ../runs/full
```

- 用 `--class-id` 选择检测器的目标类别，在配置中用 `label_id` 指定参考掩膜对应的体素标签值。
- 需要评分时加 `--gt ../data/label.nii.gz`。多份 CT 可以在 `--ct` 后依次列出，`--gt` 后按相同顺序提供标注。
- 配置好 GPU 环境后可加 `--device cuda:0`。若 CT 缺少空间单位，请先核实仿射矩阵使用毫米，再决定是否加 `--assume-mm`。

## 让推理配置匹配训练方式

| 配置 | 输入方式 | 默认推理策略 |
|---|---|---|
| [肾肿瘤 YOLO11](configs/renal_yolo11.json) | 原始数组顺序，相邻三层，−200 至 300 HU | 256 × 256 重叠图块、选择性复检、轨迹筛选 |
| [KiTS YOLOv8](configs/kits_yolov8.json) | RAS 方向，单层灰度复制三通道，−160 至 240 HU | 整层检测，关闭复检和轨迹筛选 |

更换模型时，对照训练图像的生成方式核对强度窗、方向、通道顺序、类别和裁剪几何。仅凭权重无法确定这些设置。其他后端可以实现 [`Detector.predict`](ct_pipeline/detect.py)，再交给 [`run_case`](ct_pipeline/__main__.py)。

每次运行的 `run.json` 记录实际配置和权重哈希。每份 CT 有独立编号目录，保存检测框。启用分割后，目录还会包含提示记录，以及恢复到原 CT 几何的 `raw.nii.gz`、`refined.nii.gz`。前景非空时导出 `surface.stl`，可以用 `--no-mesh` 关闭。可选评分见 `summary.json`。

## 实测范围与局限

**通用入口。** 已在 CPU 上用 YOLOv8n 和 YOLO11s-P2 分别跑过同一段 7 层 CT，两次都完成了检测、前景选点、SAM 分割、STL 导出和评分。该检查验证了模型接入能力。新入口在完整外部数据集上的表现仍待测量。

**历史肾肿瘤实验。** AIE3005 案例采用夏同学提供的 YOLO11s-P2 V14 权重。原流程在 RCC-AID 的 8 位开发患者上评价了 611 层 CT，其中 129 层阳性。这批患者参与了选模与调参，下表只代表这次开发集实验。

| 历史阶段 | 命中阳性层 | 误报框 | 召回率 | 精确率 |
|---|---:|---:|---:|---:|
| 首轮检测 | 96 / 129 | 113 | 74.42% | 45.93% |
| 选择性复检 | 106 / 129 | 213 | 82.17% | 33.23% |
| 最终轨迹筛选 | 106 / 129 | 27 | 82.17% | 79.70% |

最终 F1 为 **80.92%**，合并 Dice 为 **0.8630**，患者等权 3D Dice 为 **0.6701**。肿瘤面积小于 256 像素的 13 个阳性层只命中 2 个。下一步值得单独检验微调时保留这些小截面的效果。

[检测各阶段](results/detection_summary.csv) · [分割对照](results/segmentation_summary.csv) · [按切片面积分组](results/dev8_slice_area.csv) · [训练样本统计](results/training/positive_counts.csv)

## 仓库自检

两项检查都不需要病例或权重。第一项只用 Python 标准库，从公开计数复算汇总指标。第二项需安装上面的依赖，用合成输入检查预处理、跨层筛选、坐标还原、评分和网格导出。

```sh
python -B tools/check_results.py
python -B -m unittest discover -s integration -v
```

公开版包含通用推理代码和历史实验汇总。原始训练材料、影像、标注、模型权重和逐例预测均未公开，完整复现实验仍需额外输入。

[模型接入](docs/pipeline.md) · [案例架构](docs/architecture.md) · [项目评估与路线图](docs/roadmap.md) · [训练数据](docs/training-data.md) · [数据与模型来源](NOTICE.md)

本项目用于课程与研究，尚未经过临床用途验证。
