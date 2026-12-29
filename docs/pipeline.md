# 更换 YOLO 并接入推理链路

[项目首页](../README.md) · [肾肿瘤案例](architecture.md)

`ct_pipeline` 处理用户提供的 NIfTI 和模型，不要求病例名单、历史检测缓存、特定权重哈希或预设候选框数量。一次运行选择一个目标类别。

## 1. 从训练设置确定配置

从 [三层图块](../configs/renal_yolo11.json) 或 [单层整图](../configs/kits_yolov8.json) 复制一份 JSON。根据训练时导出图像的代码或样例核对下表。权重文件无法完整描述这些数据处理选择。

| 字段 | 约定 |
|---|---|
| `layout` | `native` 直接以原始数组的第 0、1、2 轴作为行、列、层。`ras_xy` 先重排到 RAS，再将每层转置为图像的行列顺序。输出掩膜会恢复到输入 CT 的体素顺序 |
| `channels` | `neighbors` 按前、中、后三层输入，边界重复端层。`repeat` 将中心层复制三遍。两者都生成三通道张量 |
| `window` | 检测器使用的 HU 下、上限。截断并量化至 8 位后除以 255。SAM 与选点模型沿用各自的预处理 |
| `class_id` / `label_id` | 前者是 YOLO 权重里的类别号，后者是 GT 文件的体素标签值。例如模型类别 0 可对应标注类别 2。命令行 `--class-id` 仅覆盖前者 |
| `tile` / `stride` | 同时设 0 使用整层。非零时以原图像素为单位裁正方形窗口，步长不得超过窗口。尾端补齐一个靠边窗口 |
| `image_size` / `batch` | YOLO 的方形输入尺寸与每批图块数。非正方形图像等比例补边后缩放，输出框自动逆变换 |
| `confidence` / `nms_iou` / `merge_iou` / `max_det` | 检测置信度、块内 NMS、同层跨块合并阈值及每块检测上限 |
| `tta_gate` / `tta_size` | 最高分低于门槛或无检测时，增加翻转、补充网格和另一个尺度的复检。每层最多补一个框。门槛设 0 关闭 |
| `filter_tracks` | `false` 直接采用复检后的原生框。开启时先约束新增框并去除不稳定轨迹，再按轨迹长度筛选。不同层厚下应重新检查阈值 |
| `link_iou` / `max_gap` / `min_track` / `small_side` | 关联 IoU、允许跳过的空层数、最终最短轨迹和小框等效边长。首轮稳定性要求轨迹至少三框或含小框。最终全小框轨迹至少两框 |
| `refine_mm` | 掩膜相邻层支持半径，以毫米计。0 关闭。体素间距来自 NIfTI 仿射矩阵 |

如只想测新模型的首轮表现，可先设 `tta_gate=0`、`filter_tracks=false`。比较权重效果时应固定其余条件。新的模型若依赖特殊强度标准化、不同通道顺序或不同几何变换，需要扩展 [detect.py](../ct_pipeline/detect.py) 的输入处理。

## 2. 运行与输出

```sh
python -m ct_pipeline --ct ../data/a.nii.gz ../data/b.nii.gz --gt ../data/a_seg.nii.gz ../data/b_seg.nii.gz --weights ../models/best.pt --config configs/kits_yolov8.json --class-id 0 --sam ../models/sam_vit_b_01ec64.pth --point ../models/point_unet.pt --device cpu --out ../runs/kits-01
```

- 仅检测时不传 `--sam` 和 `--point`。单独传 `--sam` 时，框直接提示 SAM ViT-B。传入 `--point` 时加载本项目的单通道 96² PointUNet，候选点不足时仍可用框提示。更换器官或成像域后建议先比较纯框与框加点。
- 使用 CUDA 时安装匹配的 PyTorch 后加 `--device cuda:0`。不需要表面时加 `--no-mesh`。若空间单位未知，先核实仿射矩阵对应毫米，再决定是否加 `--assume-mm`。也可以关闭修正与网格导出以保留体素掩膜。
- `run.json` 保存实际配置、权重指纹、类别和环境。`summary.json` 保存各体积的 CT 指纹、框数、选点数及可选的评价。按参数顺序生成 `volume_001` 等目录。多病例间不会连接轨迹。
- `detections.json` 按层列出 `first / tta / supported / final` 四阶段。每个框是 `[x1, y1, x2, y2, score]`，x 为列、y 为行，右下边界不含。坐标属于工作平面，`case.json` 记录该平面的形状与仿射。层序从 0 起。
- `prompts.json` 记录框和实际点。`raw.nii.gz` 与 `refined.nii.gz` 在输入 CT 的坐标系保存。`surface.stl` 来自修正后的非空前景，以 RAS 毫米表示。空预测保留全零掩膜，网格面数为 0。
- GT 仅在推理和导出后读取，形状与仿射必须匹配。按每层整体外接框 IoU ≥ 0.50 最多命中一次，适用于该项目的评价定义。每个 CT 体积单独算 Dice，双方均为空的体积不进入等权平均，报告给出有效数量。多个扫描来自同一人时，体积等权和患者等权会不同。

## 3. 新模型接口

[UltralyticsDetector](../ct_pipeline/detect.py) 接受可信的本地 Ultralytics `detect` 类 `.pt`，输入通道数为 3。它先按目标类别筛框，再把每个输入图块的检测返回给通用流程。预测端只需实现 `Detector.predict(batch)`，输入为 `float32[N,3,H,W]`，取值 0–1。返回长度为 N 的列表，每项是该图块上的目标框列表，允许空列表。输出使用图块像素坐标并保留模型置信度。

其他框架可实现同一接口，然后由 [run_case](../ct_pipeline/__main__.py) 接入。当前 CLI 没有实现 ONNX、旋转框、实例分割权重或任意原生单通道模型的直接加载。

## 4. 验证范围

使用 [推理依赖](../requirements/inference.txt) 后，运行 `python -B -m unittest discover -s integration -v` 检查通道构造、翻转及补边还原、跨层筛选、仿射往返、评价和 STL。无需影像或模型文件。

另用同一段已知有目标的 7 层 CT，在 CPU 上分别跑过 YOLO11s-P2 和本机 KiTS23 YOLOv8n。两次都经过 PointUNet、SAM ViT-B、相邻层修正、掩膜写回、网格导出和评分。该检查只验证接入能力。此前 611 层的成绩仍属于历史 Dev8 流程。新入口以现场检测决定复检，采用通用预测接口，与旧版的缓存门控和推理实现存在差异。
