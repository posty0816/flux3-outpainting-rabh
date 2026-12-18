# FLUX 3 扩图与实验复现指南

**若用自己的照片扩图，无需下载COCO数据集。** 如果环境和模型权重都已准备好，直接从[第 6 节](#6-用自己的图片扩图)开始。

| 你想做什么 | 操作顺序 |
|---|---|
| 第一次运行扩图应用 | [安装环境](#2-安装环境) → [准备模型权重](#3-准备模型权重) → [启动应用](#6-用自己的图片扩图) |
| 查看实验数据或重新绘图 | [查看已有结果](#1-查看已有结果)，只需CPU |
| 从头训练LoRA | [安装环境](#2-安装环境) → [下载基座模型](#3-准备模型权重) → [准备数据](#4-准备实验数据) → [训练](#5-训练-lora) |
| 用已有权重重算测试指标 | [安装环境](#2-安装环境) → [准备权重](#3-准备模型权重) → [恢复测试集](#4-准备实验数据) → [运行评测](#7-复现测试集结果) |

除SSH端口转发外，所有命令都在仓库根目录运行。示例使用第0张GPU，换卡时修改 `CUDA_VISIBLE_DEVICES` 的值即可。

## 1. 查看已有结果

[技术报告](TECHNICAL_REPORT.md)介绍了训练方法和实验结果。要查看具体数值，可以直接打开[四组主实验](result_snapshot/test_main_2x2.csv)、[消融实验](result_snapshot/test_ablation_summary.csv)或[配对比较](result_snapshot/test_paired.csv)。

用下面的命令核对数据清单和表格中的统计结果。这一步只用到Python 3.11标准库。

```bash
python scripts/check_release.py
```

要重绘报告中的6张图，使用 `--snapshot` 读取[仓库中的汇总表](result_snapshot/)。

```bash
python -m pip install numpy pandas pillow matplotlib
python evaluation/prepare_release.py figures --snapshot
```

图表保存在 `reports/test/snapshot_figures/`。要从预测图重新计算指标和置信区间，见[第 7 节](#7-复现测试集结果)。

## 2. 安装环境

原实验使用Linux和一张RTX 3090（24 GB）。安装前请确认系统已安装Git、Conda和NVIDIA驱动。

```bash
conda create -n flux3_repro python=3.11 -y
conda activate flux3_repro
bash scripts/setup_environment.sh
```

[安装脚本](../scripts/setup_environment.sh)会下载[指定版本的 Diffusers](../configs/diffusers_commit_final.txt) 并打上[训练补丁](diffusers_final.patch)，随后安装PyTorch 2.14.1（cu126）、torchvision 0.29.1和[项目依赖](../configs/requirements-final.txt)。安装结束后，检查终端最后一行是否显示 `CUDA available: True`。

如果终端提示 `Unexpected Diffusers commit`，说明 `third_party/diffusers/` 已经有一份不同版本的源码。先将这份源码移到其他目录，再运行安装脚本。

## 3. 准备模型权重

仓库不附带基座模型和LoRA权重。已有模型文件时，按下面的目录放好即可。

### 基座模型

下载前，先到[Black Forest Labs 的模型页面](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) 按提示申请访问权限。登录Hugging Face时，根据终端提示输入访问令牌（Token）即可。

```bash
hf auth login
hf download black-forest-labs/flux-3-image-klein-base --local-dir models/flux3-klein-base
```

下载完成后，检查 `models/flux3-klein-base/` 下是否有 `modular_model_index.json`、`text_encoder/`、`transformer/` 和 `vae/`，其中 `text_encoder/` 下应有 `tokenizer.json`。

### LoRA 权重

默认使用第750步保存的LoRA，强度为0.8。对应的验证指标见[选模记录](../configs/selected_lora.json)。

- **已有 LoRA** 时，把权重放在 `checkpoints/outpaint_r16/checkpoint-750/`。这个目录下只放一份 `.safetensors` 文件，然后跳到[第 6 节](#6-用自己的图片扩图)。
- **只有基座模型** 时，按第4、5节准备数据并训练LoRA。

## 4. 准备实验数据

从 [COCO 下载页](https://cocodataset.org/#download)下载 **2017 Val images**，将解压后的JPEG放在 `data/raw/val2017/`，保留原来的12位数字文件名。项目从这批图片中选出1300张，按[仓库里的清单](../data/manifests/)划分为1000张训练图、100张验证图和200张测试图。

如果图片已存放在其他目录，给下面的 `restore_dataset.py` 命令加上 `--source-dir /path/to/val2017` 即可。

**只跑测试集** 时，恢复200张测试图后直接进入[第 7 节](#7-复现测试集结果)。

```bash
python scripts/restore_dataset.py --split test
```

**准备训练 LoRA** 时，运行下面三条命令。脚本会按清单生成目标图、条件图和掩码，检查全部1300组样本，再把训练集导出为Parquet文件。

```bash
python scripts/restore_dataset.py
python scripts/check_dataset.py
python scripts/export_hf_dataset.py
```

出现 `JPEG checksum mismatch` 时，请从COCO原始压缩包中重新解压报错的图片。JPEG重新保存后，文件哈希可能会变化。

## 5. 训练 LoRA

第一次训练时，可以先用32张图跑50步，检查数据读取和显存占用。短训练的权重单独保存在 `checkpoints/smoke_v2/`。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_smoke.sh
```

[正式训练](../scripts/train_main.sh)从基座模型开始，使用全部1000张训练图，共训练1000步，每250步保存一次。输出目录为 `checkpoints/outpaint_r16/`。如果目录里已有要保留的权重，先做好备份。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_main.sh
```

训练结束后，用下面的命令检查第750步的目录。应用和测试集评测都从这里读取权重，正常情况下会列出一个文件。

```bash
find checkpoints/outpaint_r16/checkpoint-750 -maxdepth 1 -name '*.safetensors'
```

## 6. 用自己的图片扩图

在模型所在的机器上运行下面的命令，启动Gradio。使用期间保持终端开启。

```bash
CUDA_VISIBLE_DEVICES=0 python app_rabh.py
```

在本机运行时，用浏览器打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)。

在远程服务器上运行时，先转发7860端口，再打开同一地址。可以用VS Code的「端口」面板，也可以在本机另开一个终端，运行以下命令。把 `user@server` 换成你的 SSH 登录地址。

```bash
ssh -N -L 7860:127.0.0.1:7860 user@server
```

### 6.1 把一张山景照扩成方图

以一张**512 × 464**的山景照为例。想把照片扩成方图，又想给山顶上方多留一点天空，可以把缺少的48 px全部补在顶部。

1. **上传照片。** 在「上传图片」中选择原图。应用会自动生成掩码，不用提前给图片加灰边。
2. **设置方向。** 把「顶部扩展」调到48px，把默认的「右侧扩展」从128px改为0，左侧和底部都保持为0。
3. **点「预览画布」。** 检查灰色区域是否只出现在照片上方。「运行信息」中的 `canvas_size` 应为 `[512, 512]`，这也是下载图片的尺寸。
4. **点「生成并对比」。** 先用默认的扩图指令和随机种子（Seed 101）。首次生成时需要加载模型，耗时会稍长。
5. **下载结果。** 先看「边界协调 / RABH」里的天空和山脊是否自然衔接，满意后点击这张图的下载按钮，保存PNG。

页面上的三张结果来自同一次推理。**Raw** 是模型直接生成的整张图。**Paste** 把原图贴回原位，保留原有细节。**RABH** 在回贴的基础上调整接缝外侧的颜色。想看边界处理的效果，可以放大比较Paste和RABH的接缝。

### 6.2 调整构图和扩图指令

每侧可以扩展0–256px，步长为1px。至少选择一个方向，其余方向填0。下表中的尺寸按宽×高排列，原图均未缩放。

| 想要的构图 | 原图尺寸 | 左 | 上 | 右 | 下 | 输出尺寸 |
|---|---:|---:|---:|---:|---:|---:|
| 只给右侧多留一点空间 | 384 × 512 | 0 | 0 | 16 | 0 | 400 × 512 |
| 左右各补一半，把竖图扩成方图 | 384 × 512 | 64 | 0 | 64 | 0 | 512 × 512 |
| 在左侧补一点背景 | 385 × 511 | 16 | 0 | 0 | 0 | 401 × 511 |
| 把风景照向两侧展开 | 512 × 464 | 128 | 0 | 128 | 0 | 768 × 464 |

构图合适但想换个效果，可以只改Seed，比如从101改成102。

如果希望新增的天空是浅蓝色，带几缕薄云，可以把「扩图指令」改成下面这段。建议保留 `<ref_image_0>`，它代表你上传的图片。

```text
Outpaint <ref_image_0> into the gray area above the mountains. Extend the pale blue sky upward with a few thin clouds. Match the lighting of the original photo.
```

### 6.3 照片太大时怎么处理

如果预览提示画布超出限制，可以减少扩展量，或勾选「画布过大时允许等比缩小原图」后重新预览。勾选后，应用会保留你设置的扩展量，只在超限时缩小原图。

例如，一张 **2040 × 1848** 的照片向右扩展 **128 px** 时，原图会先缩小到 **592 × 537**，最终输出 **720 × 537**。此时Paste和RABH回贴的是缩小后的照片。想确认原图实际保留了多大，可以查看「运行信息」中的 `retained_image_size`。

输入图片的宽高不必是16的倍数。应用会临时将画布宽高向上补齐到16的倍数，生成后裁掉多补的部分。尺寸限制按补齐后的 `model_canvas_size` 计算，最长边不超过768px，总面积不超过393216像素。下载尺寸以 `canvas_size` 为准。

## 7. 复现测试集结果

先按[第 4 节](#4-准备实验数据)恢复200张测试图。如果扩图应用还在占用同一张GPU，回到启动应用的终端，按Ctrl+C释放显存。

### 7.1 生成 Base 和 LoRA 两组图片

两组使用同一份基座模型、同一批输入和相同的随机种子。第二组额外加载第750步的LoRA，强度为0.8。两组各生成200张Raw，推理参数见[实验配置](../configs/final_experiment.json)。

批量脚本会复用已完成的结果。如果换了权重，建议在单独的项目目录中运行，避免沿用 `outputs/benchmark/test/` 下的旧结果。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES=0
  python scripts/batch_inference.py --tag boundary_test_base --split test \
    --manifest data/manifests/test_512.jsonl --model base --strength 0 --steps 50 --seed 101
  python scripts/batch_inference.py --tag boundary_test_lora --split test \
    --manifest data/manifests/test_512.jsonl --model base --strength 0 --steps 50 --seed 101 \
    --lora-dir checkpoints/outpaint_r16/checkpoint-750 --lora-scale 0.8
)
```

推理中断后，用原来的命令继续即可。若有图片生成失败，到该组的 `seed101/records/` 目录查看报错。解决问题后，给该组的 `batch_inference.py` 命令加上 `--retry-failed` 再运行。

### 7.2 比较五种后处理方法

下面的脚本直接读取上一步的400张Raw，对每张图分别应用5种方法，共生成2000张后处理图。除了Paste和RABH，还会比较固定16px、固定32px和平滑32px三种补偿方式。首次计算LPIPS需要AlexNet权重。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES=0
  for model in base lora; do
    python scripts/evaluate_boundary.py --split test \
      --manifest data/manifests/test_512.jsonl \
      --raw-dir "outputs/benchmark/test/boundary_test_${model}/seed101/raw" \
      --run-name "test200_${model}" --device cuda
  done
  python evaluation/prepare_release.py verify
  python evaluation/evaluate.py --split test
  python evaluation/summarize.py --split test
  python evaluation/analyze_boundary_test.py --bootstrap 10000
  python evaluation/audit_raw_test.py
  python evaluation/prepare_release.py figures
)
```

`verify` 会逐图检查回贴区域的像素是否与输入一致，以及边界修正是否超出32px范围。后续脚本按源图配对比较各组结果，用10000次Bootstrap重采样估计95%置信区间。

### 7.3 查看本次实验结果

原始生成图位于 `outputs/benchmark/test/`，后处理图位于 `outputs/boundary_harmonization/`。下表中的文件路径均相对于 `reports/test/`。

| 想比较的内容 | 文件或目录 |
|---|---|
| LoRA 对回贴前图像质量的影响 | `lora_raw_comparison.csv`、`raw_paired_audit.csv` |
| Base 和 LoRA 分别搭配 Paste、RABH 的结果 | `boundary_harmonization/test_main_2x2.csv` |
| 两个模型与五种后处理的全部组合 | `boundary_harmonization/test_ablation_summary.csv` |
| 各组的指标差值、置信区间和胜负次数 | `boundary_harmonization/test_paired.csv` |
| 用本次结果绘制的图表 | `figures/` |