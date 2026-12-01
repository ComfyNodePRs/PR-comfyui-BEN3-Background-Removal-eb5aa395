# ComfyUI BEN3 去背景（comfyui-BEN3-Background-Removal）

把 [BEN3（Background Erase Network）](https://huggingface.co/PramaLLC/BEN3) 封装成 ComfyUI 自定义节点，支持**图片**与**视频**去除背景，输出前景图 + alpha 遮罩，或直接生成透明 WebM / 纯色底 MP4。

- 上游代码：https://github.com/PramaLLC/BEN3 （MIT）
- 权重：`PramaLLC/BEN3` → `ben3.pth`（约 443 MB）
- 架构：DINOv3 ViT-B/16 编码器 + DPT 解码器 + 多假设掩码（3 个候选 + 质量头选优）

## 安装

1. 把本目录放到 `ComfyUI/custom_nodes/comfyui-BEN3-Background-Removal/`。

2. 依赖（ComfyUI 便携包基本都自带，缺什么补什么）：

   ```
   python_embeded\python.exe -m pip install -r requirements.txt
   ```

   `transformers` 需要 **≥ 4.56**（必须包含 `DINOv3ViTModel`）。可用下面命令自检：

   ```
   python_embeded\python.exe -c "from transformers import DINOv3ViTModel; print('ok')"
   ```

3. 权重：放到 `ComfyUI/models/ben3/ben3.pth`。不手动放也可以——首次执行加载器时选 `ben3.pth` 会自动从 `hf-mirror.com` 下载。

4. 重启 ComfyUI，节点出现在 `BEN3` 分类下。

> 国内直连 `huggingface.co` 不通时，插件默认走镜像 `https://hf-mirror.com`；可用环境变量 `BEN3_HF_ENDPOINT` / `BEN3_HF_REPO` 改成自己的源。

## 节点

| 节点                            | 用途                                                                                                       |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **BEN3 模型加载器**             | 选权重、设备、精度、推理分辨率，输出 `BEN3_MODEL`（同一配置只加载一次，复用缓存）                          |
| **BEN3 图片去背景**             | `IMAGE` 批次进 → 前景 `IMAGE` + `MASK`。`output_rgba=true` 直接出 4 通道 RGBA，接 `SaveImage` 即得透明 PNG |
| **BEN3 视频去背景**             | 接核心节点 `Load Video` 的 `VIDEO`，输出 `VIDEO` + 文件路径，带预览                                        |
| **BEN3 视频去背景（文件路径）** | 按磁盘路径流式处理，适合长视频，不进内存吃满                                                               |

### 示例工作流

`example_workflows/` 下三个可直接拖进 ComfyUI 的工作流：

| 文件 | 链路 |
|---|---|
| `ben3_image.json` | `LoadImage` → 模型加载器 → **BEN3 图片去背景**（`output_rgba=true`）→ `SaveImage`，出透明 PNG |
| `ben3_video.json` | `Load Video` → 模型加载器 → **BEN3 视频去背景**（transparent）→ 节点自身写盘并预览透明 WebM |
| `ben3_video_file.json` | 模型加载器 → **BEN3 视频去背景（文件路径）**，把 `video_path` 改成你的视频路径即可，适合长视频 |

视频两个工作流不需要接 `Save Video`：BEN3 视频节点本身是输出节点，会把结果写进 `ComfyUI/output/` 并返回 `VIDEO` 与文件路径（想再用 `Save Video` 转码也可以接）。

### 参数要点

- `background`：`transparent`（只留前景，黑底）/ `white` / `black` / `green` / `custom`（配 `background_color`，支持 `#RRGGBB`、`r,g,b`、英文色名）/ `original`（图片节点：保留原图便于对比）。
- `batch_size`：每次送进模型的帧数。显存不够时会**自动对半降批**重试，不会直接失败。
- `image_size`：默认 1024（官方训练分辨率）。改小省显存但边缘质量下降，建议只在大图批量场景下调到 768。
- `crf`：视频编码质量，VP9 建议 18–30，H.264 建议 16–23，越小越清晰、文件越大。

## 视频输出说明

- `background=transparent` → **VP9 WebM**，alpha 存在独立 alpha 平面（容器带 `alpha_mode=1`）。
  浏览器 / Chrome / 支持 WebM alpha 的播放器可直接看到透明；用 ffmpeg 解码时必须指定 `-c:v libvpx-vp9`，否则 alpha 会被丢掉、解码出不透明画面。
- 其它颜色 → **H.264 MP4**，按纯色底合成。
- `keep_audio=true` 时用 ffmpeg 把原音轨封回去（WebM 用 libopus，MP4 用 aac）。需要 ffmpeg/ffprobe 在 PATH 中，或用 `FFMPEG_BINARY` 指定路径。

## 实测参考（1024 推理，fp16）

- 单帧约 **142 ms**，峰值显存约 **1.2 GB**（batch=1）。
- 单帧 batch=64 会 OOM，交给自动降批即可；视频默认 `batch_size=2`。

## 常见问题

- **节点不显示 / 加载后找不到 BEN3 分类**：`__init__.py` 里不能定义 `NODE_CLASS_MAPPINGS`（即使为空字典），ComfyUI 会因此走 V1 分支并跳过 `comfy_entrypoint`。本插件已按 V3 扩展方式注册，若你自行改动过请检查这一点。
- **加载报 `Missing key(s) ... encoder.model.layer.*`**：已内置兼容处理，`transformers` 5.x 会给 DINOv3 主干加一层 `model.` 前缀，本插件在加载时自动映射，无需改代码。
- **透明 WebM 看着是黑底**：多是播放器/解码器不认 VP9 alpha，换播放器或用上面的 ffmpeg 解码参数验证。
- **提示找不到 ffmpeg**：透明视频与音轨封装强依赖 ffmpeg，装一个并把 `bin` 加进 PATH。

## 许可

`ben3_arch.py` 原样内置自 PramaLLC/BEN3（MIT），仅做了两处本地改动（见文件头注释：去掉全局 `set_float32_matmul_precision`、增加权重键名映射）。模型权重许可见 Hugging Face 仓库页面。
