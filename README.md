# H3 Ref2VA 的逐帧相机和场景时间 LoRA

用多张参考图、多段参考视频和文字，预测给定相机轨迹与采样时刻的目标视频。底模用 MiniMax-H3 **Ref2VA DiT**。训练更新 DiT 的 LoRA 和并行相机注意力分支。默认分支使用 ViewNeXt 的 UCPE 射线变换和场景时间 Q/K 投影，也可选用 RICE。两种编码都使用同一场景时钟上的秒数。训练损失只监督目标视频。H3 的音频流使用加噪的零 latent，无需素材带音轨。

## 数据

数据集根目录下放 `metadata.json`。参见 [混合参考样本](metadata.example.json)。每条记录的 `video` 是目标，`references` 是输入，`camera` 可内联或指向相对于数据集根目录的 JSON。每个相机文件采用以下字段。

| 字段 | 格式 |
|---|---|
| `K` | OpenCV 像素内参，固定的 3×3 矩阵，或按原始视频帧排列的矩阵数组 |
| `c2w` | OpenCV camera-to-world，4×4 刚体矩阵，或逐帧矩阵数组。同一场景使用同一世界坐标系和长度单位 |
| `scene_time` | 单图为一个时间戳，视频为按解码显示顺序排列的每源帧时间戳列表，单位秒。同步机位在同一时刻填写相同值 |
| `size` | 可选的原始图像 `[宽, 高]`，用于检查标定尺寸 |

目标和每段视频参考都可以带 `frame_indices`，显式指定要用的源帧，索引从 0 开始。默认按媒体 PTS 以 24 fps 采样，使用所选源帧的相机和场景时间。视频截取至 H3 可编码的长度（22、39、56…帧）。目标画面等比缩放并居中裁剪，内参同步更新。参考画面保留宽高比。默认针孔路径使用去畸变素材和对应的校正内参，带标定的其他镜头见下文。若有场景的参考近深度，可在样本顶层提供正数 `near_depth`，单位与平移一致；缺省使用相机基线归一化。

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

## 在本机用静态 DL3DV 训练

`train_dl3dv_static.sh` 读取 DL3DV 的 `train/index.json` 和 JPEG 分片。每次在线采样一个场景，以可用步长 1、2 或 3 选择连续轨迹上的 73 个目标视角，再从前后各扩展 40 帧的窗口中剔除目标视角，分箱随机抽取 1–6 张参考图。参考和目标的场景时间均为 0。图像按 352×640（高×宽）缩放和中心裁切，相机内参同步变换。73 帧符合 H3 的原生长度规则，编码为 22 组 latent。训练使用固定提示词 `A camera moves through a static scene.`。

四张可见 GPU 中的第 0、1 张承载 BF16 DiT，第 2 张承载视频 VAE，第 3 张承载文本编码器。每次优化更新使用一个场景，LoRA rank 和 alpha 均为 128。下面命令执行两次参数更新。省略 `--samples_per_epoch` 时，每个 epoch 的采样次数等于训练索引的场景数。每次实验应使用独立的输出目录。

```bash
cd /data2/wzk/worldmodel/4DWorldGen
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_dl3dv_static.sh \
  --samples_per_epoch 2 --output_path outputs/dl3dv-run
```

### 八卡训练

在本机用 `bash train_dl3dv_fsdp8.sh --state_interval 50 --output_path outputs/my-run` 启动两轮训练。每张可见 GPU 有一个进程，每个进程独立采一个场景并在线编码。FSDP2 在八卡间分片 DiT、梯度和 AdamW 状态，每次优化更新使用八个场景，每轮最后一次使用剩余样本。这个入口的 LoRA rank 和 alpha 都是 32。每张卡用 nvJPEG 批量解码，并以抗锯齿 bicubic 缩放，再按标定中心裁切。CPU 路径使用 PIL Lanczos。

每轮从训练索引抽取 8,023 个样本，每个 epoch 需要 1,003 次更新。索引中有 5 个场景不足 73 个目标帧加 1 个参考帧，相应位置会改采其他场景。时间戳乱序时会同步重排 RGB 与相机，重复时间戳保留一个视角。要恢复意外中断的八卡任务，可使用相同启动参数和输出目录并添加 `--resume`，读取最近保存的 `latest.pt`。

### Pi3X 点云视频参考实验

在 DL3DV 每次抽取的 1–6 张参考图之外，额外输入一段与目标轨迹等长的无声视频。冻结的 Pi3X 使用参考图的 RGB、像素内参和 OpenCV 相机到世界位姿进行重建。对有平移基线的多视图，按已知与预测参考相机间距之比的中位数校准深度尺度，再用标定的 K 和位姿将每个深度图反投影到同一世界坐标系。依据目标相机逐帧渲染，z-buffer 选择前景，未覆盖像素填中灰。单张参考图或纯旋转缺少平移尺度约束，保留 Pi3X 原生深度单位，训练日志以 `native_pi3x_units` 标识。

原参考图和渲染视频都进入 Ref2VA 的原生参考输入。warp 第 i 帧使用目标第 i 帧的 K、c2w 和场景时间，按照现有 ViewNeXt 的单帧 patch 和稀疏寄存器规则计算位置编码。参考图与目标相机沿用原实验的坐标原点与平移尺度。

本实验和原始双轮实验均从 Ref2VA 底模初始化，使用 seed 42、LoRA rank/alpha 32、学习率 1e-4、每步 8 个场景和 73 帧 640×352 目标视频。运行命令如下。

```bash
bash train_dl3dv_fsdp8.sh --camera_encoding viewnext --pi3x_warp_reference --seed 42 \
  --num_epochs 2 --state_interval 50 --output_path outputs/dl3dv-73f-r32-a32-pi3x-warp-fsdp8
```

M360 两场对照在 CFG=1、seed 0、50 步下运行。给 `eval_mip360_infer.py` 指定新实验的 `--checkpoint`、独立的 `--output-dir`、`--scenes bicycle room` 和 `--pi3x-warp-reference`。每场保存 124 帧生成视频、输入的 warp 视频、逐帧覆盖率和用于全幅评分的 PNG。训练与推理均可覆盖本机默认 Pi3X 源码路径和模型路径。

### 固定任务 embedding

固定模式先用 Ref2VA 自带的 Qwen3-VL 对纯文字编码一次。指令要求保留源视频和参考图里的事件和画面，按照点云投影补全灰色空洞。缓存包括 1–6 张参考图的文字标签以及 73 帧或 124 帧 warp 视频的时间戳。训练按样本布局选取缓存；参考图和 warp 视频通过 VAE 进入 DiT，继续使用各自的相机位置和时间编码。当前静态 DL3DV 的实际参考输入为 1–6 张图片加一路 warp 视频。

以下命令在项目目录执行。缓存只需生成一次，训练和评测共用同一文件。

```bash
PYTHONPATH=/data2/malixin/ViewNext ../4DWorldGen-env/venv311/bin/python build_fixed_prompt.py \
  --model-root ../worldgen/weights/MiniMax-H3 --device cuda \
  --output outputs/pi3x-fixed-prompt/task.safetensors
bash train_dl3dv_fsdp8.sh --pi3x_warp_reference --camera_encoding viewnext --seed 42 \
  --fixed_prompt_cache outputs/pi3x-fixed-prompt/task.safetensors --benchmark_report_step 8 \
  --num_epochs 2 --state_interval 50 --output_path outputs/dl3dv-73f-r32-a32-pi3x-fixed-fsdp8
```

在线训练加 `--no_cpu_offload` 可让梯度检查点的激活、冻结的 Pi3X 权重和 VAE 编码结果留在 GPU。梯度检查点仍会重算前向，读图和整数序列布局仍使用 CPU。该选项只影响运行时放置，可以在同一 checkpoint 上切换并续训。

M360 评测同时传入 `--pi3x-warp-reference` 和 `--fixed-prompt-cache outputs/pi3x-fixed-prompt/task.safetensors`。训练状态与适配器保存缓存身份，以便评测和恢复时校验。

## 相机控制与权重回载

每 17 个视频帧对应五组 VAE latent，覆盖帧数依次是 1、4、4、4、4。单帧 latent 直接把相机和时间绑定到视觉 patch；四帧 latent 默认给每个原始帧增加一组 2×2 registers。参考与目标使用相同规则。每个 register 继承所属 latent 的视觉特征和噪声水平。相机分支使用跨参考与目标共享的相对场景时间；主干沿用原始 Ref2VA 位置编码。输出索引只解码目标视觉行。实现参考 [ViewNeXt 论文 §3](https://arxiv.org/html/2612.06207v1#S3)。

`epoch-N.safetensors` 包含 LoRA、相机分支和构造这些模块的参数，默认 ViewNeXt 分支也包含独立的时间投影。下面的接口用于已加载完整权重的 ViewNeXt 版本 Ref2VA pipeline，`tracks` 与训练数据集返回的 `scene_geometry` 格式一致。推理时目标只需轨迹，参考媒体要与参考轨迹按顺序对齐。原生音视频推理还需加载音频 VAE。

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

### RICE 相机编码

`--camera_encoding rice` 在 H3 的并行相机分支中使用 Atlas 风格的 RICE。每个头的 Q/K 含 28 维场景时间、40 维 patch 行坐标、40 维列坐标和 20 维射线坐标变换。坐标使用 H3 原生 32×32 像素 patch，352×640 画面对应 11 行、20 列。单帧 latent 直接在每个 patch 上使用该帧的相机。一个 latent 压缩四个 RGB 帧时，默认每个源帧使用 2×2 个相机 register。`--rice_dense_registers` 为每个源帧的每个原生 patch 分配一个 register，在此分辨率下为每帧 220 个，共享对应 latent 的视觉特征，分别使用各源帧的位姿和时间。密集模式的注意力序列更长，在线训练会用 H3 的梯度检查点把保存的中间激活移到 CPU。本文实现只处理有标定的视图，沿用 H3 的骨干网络、注意力缩放和 VAE。论文给出空间 RoPE 基数 10000，时间基数在此实现中也取 10000。相机时间全为零时，时间旋转为恒等变换。[Atlas 论文附录 A.3](https://arxiv.org/html/2612.12474v1#A3)

在本机以已有 rank-32 适配器初始化新的 RICE 训练，可从项目目录运行以下命令。它复制兼容的 LoRA、相机投影和归一化权重，旧时间 Q/K 投影仅用于原 ViewNeXt 模式。新的 RICE 分支需要训练。推理时直接加载旧适配器仍会使用原编码。正式长跑可加 `--state_interval 50` 定期保存优化器状态。之后从同一目录续训时用 `--resume` 替换 `--rice_init_adapter` 及其路径。

```bash
bash train_dl3dv_fsdp8.sh \
  --camera_encoding rice --rice_dense_registers \
  --rice_init_adapter outputs/dl3dv-73f-r32-a32-fsdp8/epoch-2.safetensors \
  --output_path outputs/dl3dv-rice-r32
```

新训练生成的适配器在 safetensors 的 `ref2va4d_v1` JSON 元数据中保存 `camera_encoding`、`rice_dense_registers` 和 `time_dim`。在已加载底模的推理 pipeline 上调用 `load_adapter(pipe, "outputs/dl3dv-rice-r32/epoch-2.safetensors")`，再按上例用 `camera_controls(pipe, tracks)` 传入参考和目标轨迹，即可按该权重保存的配置推理。无目标 RGB 时可用 `ref2va4d.data.load_camera_track` 从相机 JSON 读取目标轨迹。

当前本机 DL3DV 分片只保存针孔内参和位姿，原始畸变系数已在打包时丢弃，因此训练沿用针孔近似。现有 Mip360 评测使用去畸变图像和对应的针孔标定。对于有真实标定的原始 RGB，可在相机 JSON 中设置 `camera_model="opencv_fisheye"` 并提供四个 `distortion` 系数，或用 `camera_model="ray_lut"` 和 `ray_lut` 提供逐像素射线表。已去畸变的素材使用校正后的 `K`，可标记 `undistorted=true`。

## 验证

集成测试使用实际 H3 DiT 和 Ref2VA 打包器，缩小层数和隐藏维度，在同一噪声下分别改变三类输入的位姿及时间，并检查两次参数更新和权重回载。

```bash
export VIEWNEXT_DIR=/home/tione/notebook/projects/ViewNext
PYTHONPATH=".:$VIEWNEXT_DIR" DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch \
  "$VIEWNEXT_DIR/.venv/bin/python" tests/test_training.py
```

设置 `REF2VA_TEST_DEVICE=cuda` 可在 GPU 上运行同一测试。
