# Renal CT case study · 肾肿瘤案例

[English](../README.md) · [中文首页](../README.zh-CN.md) · [模型接入](pipeline.md) · [后续实验](roadmap.md)

## What changes when you swap detectors?

The detector and input profile define how the CT becomes a batch of images. Downstream stages consume boxes in the working slice plane. A new checkpoint must agree with its profile on channels, orientation, windowing and target class.

| Stage | Interface | What to inspect |
|---|---|---|
| CT geometry | [Scan](../ct_pipeline/volume.py) | Native axes or RAS reorientation, voxel spacing and inverse mapping |
| Detection | [Detector.predict](../ct_pipeline/detect.py) | One list of boxes per input image. Tiling, unpadding and flipping are undone before merging |
| Slice filtering | [filter_slices](../ct_pipeline/detect.py) | Raw and second-pass boxes, support on nearby slices, track length |
| Prompting | [PointUNet](../ct_pipeline/point.py) and [SAM](../ct_pipeline/segment.py) | Box alone or box plus one foreground point. Slices without boxes skip SAM |
| Export and scoring | [run_case](../ct_pipeline/__main__.py) | NIfTI masks in input geometry, STL vertices in RAS millimetres, optional reference labels |

## What changed the historical results?

V14 names the experiment. Its detector was YOLO11s-P2. The original implementation included a cached second-pass trigger. The portable CLI decides from live detections, so its output can differ even with the same weights.

On the eight development patients, the second pass recovered 10 positive slices and added 100 false-positive boxes. Cross-slice filtering then removed 186 of the 213 false positives while retaining 106 matched slices. Those counts are specific to this cohort. The detector can miss a small cross-section, leaving SAM without a prompt.

| Historical prompts and refinement | Pooled Dice | Mean patient 3D Dice |
|---|---:|---:|
| V1 · 199 boxes with points | 0.7927 | 0.5597 |
| V2 · 133 boxes alone | 0.8584 | 0.6641 |
| V2 · 133 boxes with points | 0.8596 | 0.6680 |
| V2 · boxes with points and adjacent-slice refinement | 0.8630 | 0.6701 |

Pooled Dice sums voxel counts before computing the ratio. The patient mean gives each patient equal weight. An improvement in the pooled number can mask poor results on smaller volumes. See the [segmentation controls](../results/segmentation_summary.csv) and [detection counts](../results/detection_summary.csv).

## 如何解读这组结果

1. **每层最多命中一次。** 用标签 2 在该层的整体外接框作为目标。最佳匹配的交并比达到 0.50 即记为命中，额外的预测框计作误报。召回率分母是 129 个阳性层，精确率分母是 133 个预测框。两者都不能代表患者级检出率。
2. **V1 和 V2 采用不同的候选框。** V1 先检查复检框的邻层支持和首轮轨迹稳定性，保留 199 个框。V2 在同一患者内关联这些框，允许跨过至多 3 个空层。保留长度至少 7 的轨迹，或至少 2 框且每框面积均小于 32² 像素的轨迹，最终得到 127 层上的 133 个框。
3. **固定框后再评价分割。** 对同一组 V2 框加入 PointUNet 选出的点，患者等权 Dice 从 0.6641 变为 0.6680。再用相邻层前景约束修正掩膜，得到 0.6701。该对照不能说明更换检测器后仍有同样收益。
4. **下一轮优先检查小截面。** 1–255 像素组仅命中 2/13 层，至少 256 像素组命中 104/116 层。小截面可能来自大病灶的边缘。建议按患者留出测试集，固定其余条件，单独测量训练采样和跨层筛选对这两组的影响。

[面积分组](../results/dev8_slice_area.csv) · [训练与开发划分](training-data.md) · [数据与模型来源](../NOTICE.md)
