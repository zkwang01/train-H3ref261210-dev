# H3 Ref2VA 的逐帧相机和场景时间 LoRA

用多张参考图、多段参考视频和文字，预测给定相机轨迹与采样时刻的目标视频。底模用 MiniMax-H3 **Ref2VA DiT**。训练更新 DiT 的 LoRA、ViewNeXt 并行相机注意力分支和分支里的场景时间 Q/K 投影。相机使用 UCPE 射线变换，时间使用同一场景时钟上的秒数。训练损失只监督目标视频。H3 的音频流使用加噪的零 latent，无需素材带音轨。

## 数据

数据集根目录下放 `metadata.json`。参见 [混合参考样本](metadata.example.json)。每条记录的 `video` 是目标，`references` 是输入，`camera` 可内联或指向相对于数据集根目录的 JSON。每个相机文件采用以下字段。

| 字段 | 格式 |
|---|---|
| `K` | OpenCV 像素内参，固定的 3×3 矩阵，或按原始视频帧排列的矩阵数组 |
| `c2w` | OpenCV camera-to-world，4×4 刚体矩阵，或逐帧矩阵数组。同一场景使用同一世界坐标系和长度单位 |
| `scene_time` | 单图为一个时间戳，视频为按解码显示顺序排列的每源帧时间戳列表，单位秒。同步机位在同一时刻填写相同值 |
| `size` | 可选的原始图像 `[宽, 高]`，用于检查标定尺寸 |

目标和每段视频参考都可以带 `frame_indices`，显式指定要用的源帧，索引从 0 开始。默认按媒体 PTS 以 24 fps 采样，使用所选源帧的相机和场景时间。视频截取至 H3 可编码的长度（22、39、56…帧）。目标画面等比缩放并居中裁剪，内参同步更新。参考画面保留宽高比。相机使用去畸变后的内参和素材。若有场景的参考近深度，可在样本顶层提供正数 `near_depth`，单位与平移一致；缺省使用相机基线归一化。

## 训练

运行环境需要 [ViewNeXt 源码和依赖](https://github.com/phai-lab/ViewNext)、PyAV 和 CUDA。入口优先使用 `VIEWNEXT_DIR/.venv/bin/python`，可用 `PYTHON` 切换解释器。当前工作区默认已指向本地 ViewNeXt checkout。BF16 本地模型根目录应含有 `Ref2VA/processor/`、`Ref2VA/text_encoder/`、`Ref2VA/video_vae/source/model.safetensors` 和 `Ref2VA/transformer/`。省略 `--model_root` 时，DiffSynth 按官方模型 ID 获取相应组件。

```bash
cd /home/tione/notebook/code/4Dworldgen
bash train_ref2va_lora.sh /path/to/dataset \
  --model_root /path/to/MiniMax-H3 \
  --viewnext_adapter /home/tione/notebook/model_assets/viewnext/ViewNeXt/viewnext.safetensors \
  --height 480 --width 832 --num_frames 39 \
  --lora_rank 128 --learning_rate 1e-4 --num_epochs 1 \
  --flow_shift 12 --audio_flow_shift 3 \
  --output_path ./outputs/first-run
```

`--viewnext_adapter` 从发布权重初始化空间相机分支，新增时间投影由当前模型初始化。省略此选项会从零学习相机控制。默认单 GPU，先冻结编码器缓存训练数据，再释放编码器并训练 DiT。默认临时缓存位于输出目录的父目录下。显存不足时可先减少帧数、目标分辨率和参考图短边。参考视频和目标视频各自需要至少 2×2 个 DiT 空间 patch（宽、高均至少 64 像素）。

分开运行两个阶段可复用缓存。首次准备时使用尚不存在的缓存目录，重复实验时使用 `--stage train`。缓存固定了样本、分辨率、采样帧、提示词和几何标注；改变这些输入时应重建。

```bash
bash train_ref2va_lora.sh /path/to/dataset --stage prepare \
  --model_root /path/to/MiniMax-H3 --cache_dir ./cache/experiment-1
bash train_ref2va_lora.sh /path/to/dataset --stage train \
  --model_root /path/to/MiniMax-H3 --cache_dir ./cache/experiment-1 \
  --viewnext_adapter /path/to/viewnext.safetensors --output_path ./outputs/experiment-1
```

若使用现成的 NF4 权重，传入 `--nf4_dir /path/to/MiniMax-H3-NF4`，其中需有 Ref2VA DiT、文本编码器、视频 VAE 三个官方 NF4 文件。`processor` 仍从原始 Ref2VA 加载。NF4 需要 bitsandbytes。如果 ViewNeXt 的发布包缺少量化后端，设置 `DIFFSYNTH_DIR` 指向具有该后端的完整 [DiffSynth-Studio checkout](https://github.com/modelscope/DiffSynth-Studio)。

## 相机控制与权重回载

每 17 个视频帧对应五组 VAE latent，覆盖帧数依次是 1、4、4、4、4。单帧 latent 直接把相机和时间绑定到视觉 patch；四帧 latent 为每个原始帧增加一组 2×2 registers。参考与目标使用相同规则。每个 register 继承所属 latent 的视觉特征和噪声水平。相机分支使用跨参考与目标共享的相对场景时间；主干沿用原始 Ref2VA 位置编码。输出索引只解码目标视觉行。实现参考 [ViewNeXt 论文 §3](https://arxiv.org/html/2612.06207v1#S3)。

`epoch-N.safetensors` 包含 LoRA、空间相机分支、时间投影以及构造这些模块的参数。下面的接口用于已加载完整权重的 ViewNeXt 版本 Ref2VA pipeline，`tracks` 与训练数据集返回的 `scene_geometry` 格式一致。推理时目标只需轨迹，参考媒体要与参考轨迹按顺序对齐。原生音视频推理还需加载音频 VAE。

```python
from ref2va4d.adapter import camera_controls
from ref2va4d.training import load_adapter

load_adapter(pipe, "outputs/first-run/epoch-1.safetensors")
pipe.eval()
with camera_controls(pipe, tracks):
    frames, audio = pipe(prompt=prompt, references=references, height=480, width=832,
                         num_frames=len(tracks["target"]["scene_time"]), seed=42,
                         ref_image_short_edge=768, ref_video_short_edge=480,
                         ref_video_max_pixels=480 * 832)
```

## 验证

集成测试使用实际 H3 DiT 和 Ref2VA 打包器，缩小层数和隐藏维度，在同一噪声下分别改变三类输入的位姿及时间，并检查两次参数更新和权重回载。

```bash
export VIEWNEXT_DIR=/home/tione/notebook/projects/ViewNext
PYTHONPATH=".:$VIEWNEXT_DIR" DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch \
  "$VIEWNEXT_DIR/.venv/bin/python" tests/test_training.py
```

设置 `REF2VA_TEST_DEVICE=cuda` 可在 GPU 上运行同一测试。
