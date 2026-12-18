# FLUX 3 Image Klein 扩图与边界协调

做扩图时，模型会重新生成整张画布，原图区域的颜色和细节也可能随之发生变化，如果直接将原图贴回原位置虽然能保留住细节，但原图与扩展区域之间的色差可能会导致明显的接缝。

为此，本项目通过LoRA微调减小模型对原图区域的重建误差，随后计算原图与重建结果在对应位置上的颜色差异（即颜色残差），并利用这一差异调整扩展区域中靠近接缝的像素颜色，使原图与扩展区域之间的过渡更加自然。

[方法与消融实验](docs/TECHNICAL_REPORT.md) · [安装和复现](docs/REPRODUCE.md) · [实验数据表](docs/result_snapshot/) · [RABH 源码](src/harmonization.py)

<!-- example:start -->

| 输入画布 · 灰色为待生成区域 | LoRA + RABH · 向右扩展 128 px |
|:---:|:---:|
| ![输入画布](docs/examples/condition.png) | ![右侧扩图结果](docs/examples/rabh.png) |

[输入图](docs/examples/input.png) 512 × 384 → 640 × 384。保留区域与输入图逐像素一致。可用[本次参数](docs/examples/settings.json)在应用中重跑。

<details>
<summary>查看接缝中段的 4 倍放大图</summary>

| 直接回贴 · Paste | 边界协调 · RABH |
|:---:|:---:|
| ![直接回贴局部](docs/examples/paste_detail.png) | ![边界协调局部](docs/examples/rabh_detail.png) |

两图来自同一次推理，取接缝两侧各 64 px。竖直接缝位于图像正中，左半侧为保留区。[查看直接回贴全图](docs/examples/paste.png)

</details>

<!-- example:end -->

示例原图为作者实拍。

## 在同一张生成图上比较两种处理

**Paste** 只回贴原图。**RABH**（Residual-guided Adaptive Boundary Harmonization）先沿边界估计局部颜色残差，再让补偿量向外逐渐衰减。残差变化越大，补偿带越窄。两种处理共用一次模型推理，都把已知区域恢复为输入像素。

在200张测试图上，固定LoRA输出，只把Paste换成RABH，接缝梯度误差从**0.050687降至0.042642**，相对下降**15.87%**。其中180张改善，20张退化。

| 生成模型 | 后处理 | 接缝梯度误差 ↓ | 扩展区 LPIPS ↓ | 已知区逐像素一致 |
|---|---|---:|---:|---:|
| Base | Paste | 0.053189 | 0.455837 | 200/200 |
| Base + LoRA | Paste | 0.050687 | 0.451576 | 200/200 |
| Base | RABH | 0.044002 | 0.455767 | 200/200 |
| Base + LoRA | RABH | **0.042642** | **0.451365** | 200/200 |

![两种模型与两种后处理方式的接缝梯度误差](docs/figures/03_main_seam.png)

- **训练贡献**　在贴回原图之前，LoRA将原图区域的PSNR从30.11提升至30.95dB，说明微调改善了模型对原图的重建能力，表中的逐像素一致来自回贴操作。
- **完整方案**　相对Base+Paste，LoRA+RABH的接缝误差下降19.83%，182张改善。
- **自适应宽度**　与固定32px的平滑补偿相比，扩展区域修改比例从25.45%降至17.94%，减少了对生成内容的干预。两者在紧贴接缝的第一层像素使用相同的补偿，所以接缝误差相同。

以上结果来自COCO 2017 val中留出的200张图，输出为512×512，使用一个训练检查点和固定推理种子。RABH主要用于缓解接缝附近的局部色差，无法解决物体错位等结构性问题。以真实图像为参照，LoRA的生成结果经过RABH处理后，边界区域的梯度误差较处理前增加了0.34%，表明了接缝色差的改善也伴随着局部梯度误差的小幅上升。

## 快速检查

在仓库根目录运行以下命令，无需下载模型或原图。第一条命令只用 Python 3.11 标准库。重绘图表还需要 NumPy、pandas、Pillow 和 Matplotlib，安装方法见[复现指南第 1 节](docs/REPRODUCE.md#1-查看已有结果)。

```bash
python scripts/check_release.py
python evaluation/prepare_release.py figures --snapshot
```

第一条检查数据划分、哈希和结果表之间的一致性。第二条从仓库内的CSV重绘六张图，保存到 `reports/test/snapshot_figures/`。如需从图像重新计算指标，见[复现指南](docs/REPRODUCE.md)。

## 运行扩图应用

仓库不附带基座、LoRA权重或COCO图片。按[复现指南](docs/REPRODUCE.md)安装依赖，准备`models/flux3-klein-base/`和`checkpoints/outpaint_r16/checkpoint-750/`。没有现成适配器时，可按指南从训练集生成。

```bash
CUDA_VISIBLE_DEVICES=0 python app_rabh.py
```

打开 [本地页面](http://127.0.0.1:7860)，上传图片，设置四边扩展量，预览后生成。指令可编辑，建议保留`<ref_image_0>`。例如384×512的输入向右扩16 px后得到400×512。

四边可独立设置，每侧0–256px，步长1px。只向左扩展时，将默认的右侧128 px改为0。例如385 × 511的图片只向左扩16px，预览和输出都是401×511。

模型内部将宽高向上补齐到16的倍数，推理后裁去补齐部分，再回贴原图并修正边界。对齐后的模型画布最长边为768px，面积上限为393216像素。只有超出上限且勾选允许缩小时，应用才会缩小原图。此时回贴的是预览中的缩小版本。

## 仓库入口

| 用途 | 位置 |
|---|---|
| 画布、模型及推理 | [画布](src/canvas.py) · [推理引擎](src/pipeline.py) · [应用](app_rabh.py) |
| 用自己的图片扩图 | [启动应用](app_rabh.py) · [操作步骤](docs/REPRODUCE.md#6-用自己的图片扩图) |
| 按已发布划分重建图像 | [数据清单](data/manifests/) · [图像重建](scripts/restore_dataset.py) |
| 训练与显存优化 | [训练脚本](scripts/train_main.sh) · [Diffusers 补丁](docs/diffusers_final.patch) |
| 批量生成与消融 | [生成](scripts/batch_inference.py) · [后处理](scripts/evaluate_boundary.py) · [配对统计](evaluation/analyze_boundary_test.py) |
| 来源和使用条款 | [第三方说明](THIRD_PARTY_NOTICES.md) |

## 许可

本项目的原创代码采用 [Apache License 2.0](LICENSE) 发布。
第三方代码、模型权重、数据集和图片各自遵循原有许可，
详见[第三方说明](THIRD_PARTY_NOTICES.md)。