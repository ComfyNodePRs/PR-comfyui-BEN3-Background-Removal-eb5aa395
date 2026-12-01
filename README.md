# comfyui-BEN3-Background-Removal

![license](https://img.shields.io/badge/license-MIT-green)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![ComfyUI](https://img.shields.io/badge/ComfyUI-%E2%89%A5%200.3.0-orange)

![BEN3 预览](https://raw.githubusercontent.com/wanaigc/comfyui-BEN3-Background-Removal/main/preview.png)

*`LoadImage → BEN3 模型加载器 → BEN3 图片去背景（transparent, output_rgba）→ SaveImage`，1024/fp16 下单帧约 0.08 s。*

**中文**：把 [BEN3（Background Erase Network）](https://huggingface.co/PramaLLC/BEN3) 封装成 ComfyUI 自定义节点，图片与视频都能去背景，输出前景 + alpha 遮罩，或直接生成透明 WebM / 纯色底 MP4。

**English**：ComfyUI nodes for [BEN3](https://huggingface.co/PramaLLC/BEN3) — DINOv3 + DPT multi-hypothesis matting for **image and video** background removal. Outputs RGBA foreground + mask, or writes alpha WebM / solid-background MP4 directly.

- 上游代码：[PramaLLC/BEN3](https://github.com/PramaLLC/BEN3)（MIT）
- 权重：`PramaLLC/BEN3` → `ben3.pth`（约 443 MB，首次使用自动下载）
- 架构：DINOv3 ViT-B/16 编码器 + DPT 解码器 + 多假设掩码（3 个候选，质量头选优）
- 兼容：ComfyUI ≥ 0.3.0（走新版 V3 扩展注册）、Python ≥ 3.10

## 特性

- 图片批量进、批量出，`output_rgba=true` 直接产出 4 通道 PNG（透明底）。
- 视频两条链路：内存帧链路（接 `Load Video`）与磁盘流式链路（长视频不吃爆内存）。
- 透明视频用 ffmpeg + libvpx-vp9 编 VP9 WebM，alpha 真实写进独立平面，不是"黑底假装透明"。
- 显存不足自动对半降 `batch_size` 重试，不会一上来就 OOM。
- 国内网络默认走 `hf-mirror.com` 下载权重，可换源。

## 安装

**方式一：ComfyUI Manager**（发布到 Registry 后可用）

搜索 `BEN3 Background Removal` 安装，或命令行：

```
comfy node install ben3-background-removal
```

**方式二：手动**

1. 把本目录放到 `ComfyUI/custom_nodes/comfyui-BEN3-Background-Removal/`。
2. 依赖（便携包基本自带，缺什么补什么）：

   ```
   python_embeded\python.exe -m pip install -r requirements.txt
   ```

   `transformers` 必须 **≥ 4.56**（要含 `DINOv3ViTModel`），自检：

   ```
   python_embeded\python.exe -c "from transformers import DINOv3ViTModel; print('ok')"
   ```

3. 权重放到 `ComfyUI/models/ben3/ben3.pth`。也可以不放——首次执行加载器时选 `ben3.pth` 会自动下载。
4. 重启 ComfyUI，节点出现在 `BEN3` 分类下。

> **外网依赖**：透明视频 + 音轨封装需要 `ffmpeg` / `ffprobe` 在 PATH 中（或用 `FFMPEG_BINARY` 指定路径）。
> **权重镜像**：默认 `BEN3_HF_ENDPOINT=https://hf-mirror.com`、`BEN3_HF_REPO=PramaLLC/BEN3`，可自行覆盖。

## 节点

| 节点 | 用途 |
|---|---|
| **BEN3 模型加载器** | 选权重、设备、精度、推理分辨率，输出 `BEN3_MODEL`；同配置只加载一次并缓存 |
| **BEN3 图片去背景** | `IMAGE` 批次 → 前景 `IMAGE` + `MASK`；`output_rgba=true` 出 RGBA，接 `SaveImage` 得透明 PNG |
| **BEN3 视频去背景** | 接 `Load Video` 的 `VIDEO`：透明模式自写 WebM，纯色底输出 `VIDEO` 交给 `Save Video` |
| **BEN3 视频去背景（文件路径）** | 给磁盘路径，流式读写，适合长视频 |

## 示例工作流

`example_workflows/` 下四个文件，直接拖进 ComfyUI 即可（默认素材用 `ComfyUI/input/empty_room_assembly.mp4`，自己换掉即可）：

| 文件 | 链路 | 产物 |
|---|---|---|
| `ben3_image.json` | `LoadImage` → 加载器 → 图片去背景（`output_rgba=true`）→ `SaveImage` | 透明 PNG |
| `ben3_video.json` | `Load Video` → 加载器 → 视频去背景（`white`）→ `Save Video` | MP4 |
| `ben3_video_transparent.json` | `Load Video` → 加载器 → 视频去背景（`transparent`） | 透明 WebM（节点自写） |
| `ben3_video_file.json` | 加载器 → 视频去背景（文件路径） | 透明 WebM（节点自写） |

**为什么视频要分两个工作流**：透明通道只有 VP9 WebM 承载得了，而 ComfyUI 核心 `Save Video` 的编码器只有 H.264 / AV1 / ProRes（WebM 分支只给 `auto`/`av1`），编不出 alpha。所以

- `background=transparent`：节点自己用 ffmpeg + libvpx-vp9 写 `ComfyUI/output/BEN3_video_*.webm` 并带预览；
- 纯色底：节点只输出内存中的 `VIDEO`，由下游 `Save Video` 显式保存 MP4（`format=auto` 即 H.264 MP4，带音轨）。

`file_path` 输出只有 transparent 模式有值。

## 参数

| 参数 | 说明 |
|---|---|
| `background` | `transparent`（只留前景）/ `white` / `black` / `green` / `custom`（配 `background_color`，支持 `#RRGGBB`、`r,g,b`、英文色名）/ `original`（仅图片节点，保留原图对照） |
| `batch_size` | 一次送模型的帧数 / 图片数。显存不够会自动对半降批重试；视频默认 2 |
| `image_size` | 默认 1024（官方训练分辨率）。调小省显存但边缘变糙，建议不低于 768 |
| `crf` | 视频编码质量，VP9 建议 18–30、H.264 建议 16–23，越小越清晰 |
| `output_rgba` | 图片节点专用，出 4 通道 |
| `keep_audio` | 视频节点专用，保留原音轨 |
| `max_frames` | 仅文件路径节点，`0` 表示全片 |

## 视频输出说明

- `transparent` → **VP9 WebM**，容器带 `alpha_mode=1`，alpha 在独立平面。浏览器/Chrome 可直接看到透明；用 ffmpeg 解码必须显式 `-c:v libvpx-vp9`，否则 alpha 会被丢掉、解出不透明画面：

  ```
  ffmpeg -c:v libvpx-vp9 -i BEN3_video_00001_.webm -pix_fmt rgba frame.png
  ```

- 纯色底 → 接 `Save Video` 存 **H.264 MP4**。
- `keep_audio=true` 时保留音轨：透明 WebM 内用 libopus 封装，MP4 由 `Save Video` 带上。

## 性能参考

| 场景 | 数据 |
|---|---|
| 单帧 1024 / fp16 / batch=1 | 约 0.08–0.15 s（视 GPU），峰值显存约 1.2 GB |
| batch=64 | 会 OOM，交给自动降批即可 |
| 视频默认 | `batch_size=2`，24 fps 的 5 s 短片（120 帧）含模型加载约 20–40 s |

## 目录结构

```
comfyui-BEN3-Background-Removal/
├── __init__.py          # 只导出 comfy_entrypoint（V3 注册）
├── nodes.py             # 4 个节点定义
├── ben3_engine.py       # 引擎：缓存、下载、推理、合成、ffmpeg 编码
├── ben3_arch.py         # 上游 model.py 内置（MIT，两处本地适配）
├── example_workflows/   # 4 个示例工作流
└── icon.png / preview.png / banner.png
```

## 常见问题

- **节点不显示、找不到 BEN3 分类**：`__init__.py` 里不能定义 `NODE_CLASS_MAPPINGS`（空字典也不行）——ComfyUI 见到该属性就走 V1 分支，直接跳过 `comfy_entrypoint`。本插件只导出 `comfy_entrypoint`，自行改过请核对。
- **加载报 `Missing key(s) ... encoder.model.layer.*`**：`transformers` 5.x 给 DINOv3 主干加了 `model.` 前缀，插件已自动映射键名，无需改代码；若仍报错，先升级/回退 `transformers` 再试。
- **透明 WebM 看着是黑底**：多为播放器不认 VP9 alpha，换播放器或用上面的 ffmpeg 参数验证。
- **提示找不到 ffmpeg**：透明视频与音轨封装依赖它，装好后把 `bin` 加进 PATH。
- **长视频爆内存**：改用 `BEN3 视频去背景（文件路径）`，它是流式读写的。
- **首次运行很慢**：在下载 443 MB 权重，属正常；下载完成后有本地缓存。

## 许可

本插件 MIT（见 [LICENSE](LICENSE)）。`ben3_arch.py` 内置自 PramaLLC/BEN3（MIT），仅两处本地改动（文件头有注释）：去掉全局 `set_float32_matmul_precision`、增加权重键名映射。模型权重许可见 [Hugging Face 仓库页](https://huggingface.co/PramaLLC/BEN3)，第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
