"""ComfyUI 节点定义：BEN3（Background Erase Network）图片 / 视频去背景。"""

from __future__ import annotations

import os

from fractions import Fraction

import torch

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui, Input, InputImpl, Types

from . import ben3_engine as engine

BEN3_MODEL = io.Custom("BEN3_MODEL")
CATEGORY = "BEN3"


class BEN3ModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        checkpoints = engine.list_checkpoints()
        options = [engine.CKPT_FILENAME]
        options += [name for name in checkpoints if name != engine.CKPT_FILENAME]
        if not checkpoints:
            description = (
                "本地 `models/ben3/` 下暂无权重。选择 `ben3.pth` 执行时，"
                "会自动从镜像源下载（约 443 MB，需联网）。"
            )
        else:
            description = f"已检测到 {len(checkpoints)} 个权重文件（{engine.model_dir()}）。"

        return io.Schema(
            node_id="BEN3ModelLoader",
            search_aliases=["ben3", "background erase network", "load ben3"],
            display_name="BEN3 模型加载器",
            category=CATEGORY,
            description=description,
            inputs=[
                io.Combo.Input(
                    "checkpoint",
                    options=options,
                    tooltip="ben3.pth 放在 ComfyUI/models/ben3/ 下；缺失时选 ben3.pth 会自动下载。",
                ),
                io.Combo.Input("device", options=["auto", "cuda", "cpu"], default="auto"),
                io.Combo.Input(
                    "precision",
                    options=["fp16", "fp32"],
                    default="fp16",
                    tooltip="fp16 显存占用更低、速度更快；fp32 仅建议在数值异常时使用。",
                ),
                io.Int.Input(
                    "image_size",
                    default=1024,
                    min=256,
                    max=2048,
                    step=64,
                    tooltip="推理分辨率，官方权重按 1024 训练，改动会明显影响质量。",
                ),
            ],
            outputs=[BEN3_MODEL.Output(display_name="ben3_model")],
        )

    @classmethod
    def execute(cls, checkpoint, device, precision, image_size) -> io.NodeOutput:
        loaded = engine.load_engine(
            checkpoint=checkpoint,
            device=device,
            fp16=(precision == "fp16"),
            image_size=image_size,
        )
        return io.NodeOutput(loaded)


class BEN3RemoveBackground(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BEN3RemoveBackground",
            search_aliases=["ben3 image", "remove background", "抠图", "去背景"],
            display_name="BEN3 图片去背景",
            category=CATEGORY,
            description=(
                "对单张图片或整批帧去除背景，输出前景图与 alpha 遮罩。"
                "背景模式 transparent 会得到“黑底 + alpha”的效果，配合 MASK 可做任意合成。"
            ),
            inputs=[
                BEN3_MODEL.Input("ben3_model"),
                io.Image.Input("images", tooltip="支持批次；批次里的帧按 batch_size 分批推理。"),
                io.Combo.Input(
                    "background",
                    options=engine.BACKGROUND_MODES,
                    default="transparent",
                    tooltip="transparent=仅保留前景（黑底），white/black/green/custom=铺纯色底，original=保留原图。",
                ),
                io.String.Input(
                    "background_color",
                    default="#00FF00",
                    tooltip="background=custom 时生效，支持 #RRGGBB、r,g,b 或英文颜色名。",
                ),
                io.Int.Input(
                    "batch_size",
                    default=1,
                    min=1,
                    max=64,
                    tooltip="每次送进模型的帧数；显存不足时会自动降半重试。",
                ),
                io.Boolean.Input(
                    "output_rgba",
                    default=False,
                    tooltip="开启后输出 4 通道 RGBA（alpha 直接存在第 4 通道），可直接 SaveImage 得透明 PNG；此时 background 参数不生效。",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Mask.Output(display_name="mask", tooltip="白=前景，黑=背景。"),
            ],
        )

    @classmethod
    def execute(cls, ben3_model, images, background, background_color, batch_size, output_rgba) -> io.NodeOutput:
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images 必须是 ComfyUI IMAGE 张量 [B,H,W,C]")

        pbar = comfy.utils.ProgressBar(images.shape[0])
        mask = engine.predict_masks(ben3_model, images, chunk_size=batch_size, progress=pbar)

        if output_rgba:
            result = torch.cat([images[..., :3].clamp(0.0, 1.0), mask.unsqueeze(-1)], dim=-1)
        else:
            color = engine.parse_color(background_color)
            result = engine.composite_background(images, mask, background, color)
        return io.NodeOutput(result, mask)


class BEN3VideoRemoveBackground(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BEN3VideoRemoveBackground",
            search_aliases=["ben3 video", "video background removal", "视频抠像", "视频去背景"],
            display_name="BEN3 视频去背景",
            category=CATEGORY,
            description=(
                "接收 VIDEO（例如核心节点 Load Video），逐帧抠像。"
                "background=transparent 时直接写出带 alpha 的 VP9 WebM（核心 SaveVideo 不支持 VP9 alpha）；"
                "选纯色底时只输出 VIDEO，请接到 Save Video 保存 MP4。"
            ),
            is_output_node=True,
            inputs=[
                BEN3_MODEL.Input("ben3_model"),
                io.Video.Input("video"),
                io.Combo.Input(
                    "background",
                    options=["transparent", "white", "black", "green", "custom"],
                    default="transparent",
                    tooltip="transparent → 透明 WebM；其它颜色 → MP4 合成。",
                ),
                io.String.Input("background_color", default="#00FF00"),
                io.Int.Input("batch_size", default=2, min=1, max=64, tooltip="每批解码帧数；显存不足时会自动降半重试。"),
                io.Int.Input(
                    "crf",
                    default=20,
                    min=0,
                    max=51,
                    tooltip="编码质量，数值越小画质越好、文件越大（VP9 建议 18-30，H.264 建议 16-23）。",
                ),
                io.Boolean.Input("keep_audio", default=True, tooltip="保留原视频音轨（需 ffmpeg）。"),
            ],
            outputs=[
                io.Video.Output(display_name="video", tooltip="处理后的视频，接 Save Video 即可保存 MP4。"),
                io.String.Output(display_name="file_path", tooltip="仅 transparent 模式有值（自写出的透明 WebM 绝对路径）。"),
            ],
        )

    @classmethod
    def execute(cls, ben3_model, video: Input.Video, background, background_color, batch_size, crf, keep_audio) -> io.NodeOutput:
        components = video.get_components()
        images = components.images
        if images is None or images.shape[0] == 0:
            raise ValueError("输入视频没有可用的画面帧")

        fps = float(components.frame_rate or 25.0)
        fps = fps if 0.1 < fps < 240 else 25.0
        audio = components.audio
        if audio is not None and not _audio_has_samples(audio):
            audio = None

        pbar = comfy.utils.ProgressBar(int(images.shape[0]))

        if background == "transparent":
            # 透明通道只有 VP9 WebM 能承载，核心 SaveVideo 不支持 VP9，因此这里直接落盘
            path, filename, subfolder = engine.process_video_components(
                engine=ben3_model,
                images=images,
                audio=audio,
                fps=fps,
                output_dir=folder_paths.get_output_directory(),
                filename_prefix="BEN3_video",
                mode=background,
                color=engine.parse_color(background_color),
                chunk_size=batch_size,
                crf=crf,
                keep_audio=bool(keep_audio),
                progress=pbar,
            )
            preview = ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.output)])
            return io.NodeOutput(InputImpl.VideoFromFile(path), path, ui=preview)

        # 纯色底：只合成 VIDEO，不写盘，交给下游 Save Video 显式保存
        composited, _ = engine.composite_video_tensor(
            ben3_model,
            images,
            background,
            engine.parse_color(background_color),
            batch_size,
            pbar,
        )
        video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=composited,
                audio=audio if keep_audio else None,
                frame_rate=Fraction(fps),
            )
        )
        return io.NodeOutput(video, "")


class BEN3VideoFileRemoveBackground(io.ComfyNode):
    """面向长视频：直接从磁盘流式读取，不把全部帧塞进显存/内存。"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BEN3VideoFileRemoveBackground",
            search_aliases=["ben3 video file", "long video background removal", "长视频去背景"],
            display_name="BEN3 视频去背景（文件路径）",
            category=CATEGORY,
            description=(
                "从磁盘按路径流式处理视频，适合长视频/大文件；绝对路径或 ComfyUI/input 下的相对路径均可。"
                "输出写入 ComfyUI/output。"
            ),
            is_output_node=True,
            inputs=[
                BEN3_MODEL.Input("ben3_model"),
                io.String.Input("video_path", default="", tooltip="视频文件路径；相对路径按 ComfyUI/input 解析。"),
                io.Combo.Input(
                    "background",
                    options=["transparent", "white", "black", "green", "custom"],
                    default="transparent",
                    tooltip="transparent 输出透明 WebM；其余按纯色底合成 MP4。",
                ),
                io.String.Input("background_color", default="#00FF00"),
                io.Int.Input("batch_size", default=2, min=1, max=64, tooltip="每次送进模型的帧数；显存不足时会自动降半重试。"),
                io.Int.Input("max_frames", default=0, min=0, max=100000, tooltip="0=处理完整视频；>0 仅处理前 N 帧。"),
                io.Boolean.Input("keep_audio", default=True),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
                io.String.Output(display_name="file_path"),
            ],
        )

    @classmethod
    def execute(cls, ben3_model, video_path, background, background_color, batch_size, max_frames, keep_audio) -> io.NodeOutput:
        resolved = _resolve_video_path(video_path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"找不到视频文件：{resolved}")

        out_dir = folder_paths.get_output_directory()
        _, name, counter, subfolder, _ = folder_paths.get_save_image_path("BEN3_video", out_dir, 0, 0)
        ext = "webm" if background == "transparent" else "mp4"
        target = os.path.join(out_dir, subfolder, f"{name}_{counter:05}_.{ext}")

        if background == "transparent":
            produced = ben3_model.segment_video(
                resolved,
                output_path=target,
                batch=batch_size,
                webm=True,
                max_frames=max_frames or None,
                add_audio=bool(keep_audio),
            )
        else:
            produced = ben3_model.segment_video(
                resolved,
                output_path=target,
                batch=batch_size,
                rgb_value=engine.parse_color(background_color) if background == "custom"
                else engine.BACKGROUND_COLORS.get(background, (0, 255, 0)),
                max_frames=max_frames or None,
                add_audio=bool(keep_audio),
            )

        produced = str(produced)
        preview = ui.PreviewVideo([
            ui.SavedResult(os.path.basename(produced), subfolder, io.FolderType.output)
        ])
        return io.NodeOutput(InputImpl.VideoFromFile(produced), produced, ui=preview)


def _audio_has_samples(audio) -> bool:
    try:
        waveform = audio["waveform"] if isinstance(audio, dict) else audio.get("waveform")
        return waveform is not None and waveform.shape[-1] > 0
    except Exception:
        return False


def _resolve_video_path(path: str) -> str:
    value = (path or "").strip().strip('"')
    if not value:
        return value
    if os.path.isabs(value) and os.path.isfile(value):
        return value
    input_dir = folder_paths.get_input_directory()
    candidate = value if os.path.isabs(value) else os.path.join(input_dir, value)
    return os.path.abspath(candidate)


class BEN3Extension(ComfyExtension):
    async def get_node_list(self):
        return [
            BEN3ModelLoader,
            BEN3RemoveBackground,
            BEN3VideoRemoveBackground,
            BEN3VideoFileRemoveBackground,
        ]


async def comfy_entrypoint() -> BEN3Extension:
    return BEN3Extension()

