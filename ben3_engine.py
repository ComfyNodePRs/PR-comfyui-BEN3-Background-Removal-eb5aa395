"""BEN3 推理引擎封装：权重管理、张量推理、背景合成、FFmpeg 视频编码。"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from fractions import Fraction

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import folder_paths

from .ben3_arch import BEN3

MODEL_DIR_NAME = "ben3"
CKPT_FILENAME = "ben3.pth"
HF_REPO_ID = os.environ.get("BEN3_HF_REPO", "PramaLLC/BEN3")
HF_ENDPOINT = os.environ.get("BEN3_HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

_FALLBACK_FFMPEG = (
    r"I:\ComfyUI_windows_portable\ffmpeg.exe",
    r"D:\soft\ffmpeg-latest\bin\ffmpeg.exe",
)


# ---------------------------------------------------------------------------
# 模型目录 / 权重
# -------------------------------------------------------------------------

def model_dir() -> str:
    try:
        paths = folder_paths.get_folder_paths(MODEL_DIR_NAME)
    except Exception:
        paths = []
    if paths:
        return paths[0]
    base = getattr(folder_paths, "models_dir", None)
    if base is None:
        base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    return os.path.join(base, MODEL_DIR_NAME)


def list_checkpoints() -> list[str]:
    directory = model_dir()
    if not os.path.isdir(directory):
        return []
    return sorted(
        name
        for name in os.listdir(directory)
        if name.lower().endswith((".pth", ".pt")) and os.path.isfile(os.path.join(directory, name))
    )


def _download(url: str, dest: str) -> str:
    """带断点续传的下载，进度打印到 ComfyUI 控制台。"""
    part = dest + ".part"
    existing = os.path.getsize(part) if os.path.isfile(part) else 0
    headers = {"User-Agent": "comfyui-ben3"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code in (416, 404) and existing:
            raise RuntimeError(
                f"下载失败（HTTP {exc.code}）：{url}\n"
                "请手动把 ben3.pth 放到 " + os.path.join(model_dir(), CKPT_FILENAME)
            ) from exc
        raise

    total = int(resp.headers.get("Content-Length") or 0) + existing
    mode = "ab" if existing and resp.status == 206 else "wb"
    downloaded = existing if mode == "ab" else 0
    last_report = 0.0

    print(f"[BEN3] 开始下载 {os.path.basename(dest)} → {dest}（约 {total / 1024**2:.0f} MB）")
    start = time.time()
    with open(part, mode) as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_report > 2.0:
                speed = downloaded / max(now - start, 1e-6) / 1024**2
                pct = f"{downloaded / total * 100:5.1f}%" if total else "  ?  "
                print(f"\r[BEN3] {pct}  {downloaded / 1024**2:7.1f}/{total / 1024**2:.0f} MB  {speed:5.2f} MB/s", end="", flush=True)
                last_report = now
    print()

    os.replace(part, dest)
    return dest


def ensure_checkpoint(filename: str = CKPT_FILENAME) -> str:
    """返回本地权重绝对路径，缺失时自动从镜像源下载。"""
    directory = model_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    if os.path.isfile(path) and os.path.getsize(path) > 1024 * 1024:
        return path
    if filename != CKPT_FILENAME:
        raise FileNotFoundError(
            f"未找到权重文件：{path}\n"
            f"请把 {filename} 放入 {directory}，或使用 {CKPT_FILENAME}（可自动下载）。"
        )
    url = f"{HF_ENDPOINT}/{HF_REPO_ID}/resolve/main/{CKPT_FILENAME}"
    try:
        return _download(url, path)
    except Exception as exc:
        raise RuntimeError(
            f"自动下载 {CKPT_FILENAME} 失败：{exc}\n"
            f"可手动下载 {url}\n并保存为 {path}（约 443 MB）。"
        ) from exc


# ---------------------------------------------------------------------------
# 引擎缓存
# ---------------------------------------------------------------------------

_ENGINES: dict[tuple, BEN3] = {}
_ENGINE_LOCK = threading.Lock()


def resolve_device(device: str) -> str:
    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[BEN3] 当前环境无可用 CUDA，自动回退到 CPU（速度会明显变慢）")
        return "cpu"
    return device


def load_engine(checkpoint: str = CKPT_FILENAME, device: str = "auto", fp16: bool = True, image_size: int = 1024) -> BEN3:
    ckpt = ensure_checkpoint(checkpoint)
    dev = resolve_device(device)
    key = (ckpt, dev, bool(fp16), int(image_size), os.path.getmtime(ckpt))
    with _ENGINE_LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            print(f"[BEN3] 加载模型 {ckpt}（device={dev}, fp16={bool(fp16) and dev != 'cpu'}, size={image_size}）")
            engine = BEN3(
                checkpoint_path=ckpt,
                image_size=int(image_size),
                device=dev,
                use_fp16=bool(fp16),
            )
            _ENGINES[key] = engine
        return engine


# ---------------------------------------------------------------------------
# 推理
# -------------------------------------------------------------------------

def _to_device_batch(frames_u8: np.ndarray, size: int, device: torch.device) -> torch.Tensor:
    """[b,H,W,3] uint8 → [b,3,size,size] float32 [0,1]，与上游 cv2.INTER_LANCZOS4 缩放一致。"""
    resized = [
        cv2.resize(frame, (size, size), interpolation=cv2.INTER_LANCZOS4)
        for frame in frames_u8
    ]
    batch = np.stack(resized, axis=0)
    return (
        torch.from_numpy(batch)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        .contiguous()
        .div_(255.0)
    )


@torch.inference_mode()
def predict_masks(
    engine: BEN3,
    images: torch.Tensor,
    chunk_size: int = 1,
    progress=None,
) -> torch.Tensor:
    """images: [B,H,W,3] float 0..1 → mask [B,H,W] float 0..1（与输入同分辨率）。

    显存不足时自动对半降低分块重试，直到 1 仍失败才报错。
    """
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"期望 IMAGE 张量为 [B,H,W,C]，实际 {tuple(images.shape)}")

    b, h, w = images.shape[0], images.shape[1], images.shape[2]
    chunk = max(1, min(int(chunk_size), b))
    size = int(engine.image_size)
    out = torch.empty((b, h, w), dtype=torch.float32)
    done = 0

    while done < b:
        take = min(chunk, b - done)
        sub = images[done:done + take, :, :, :3]
        frames_u8 = (
            sub.detach()
            .to(dtype=torch.float32)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )
        batch = _to_device_batch(frames_u8, size, engine.device)

        try:
            mask = engine.forward(batch)  # [take, size, size] float，已 sigmoid
        except torch.cuda.OutOfMemoryError as exc:  # noqa: UP041 - torch 2.x 专用异常
            torch.cuda.empty_cache()
            del batch
            if chunk <= 1:
                raise RuntimeError(
                    f"显存不足：即使单帧 {size}×{size} 也无法推理。"
                    "请把 image_size 调低（如 768），或关闭其他占用显存的程序。"
                ) from exc
            chunk = chunk // 2
            print(f"[BEN3] 显存不足，分块自动降为 {chunk}")
            continue

        mask = F.interpolate(
            mask.unsqueeze(1).to(dtype=torch.float32),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        out[done:done + take] = mask.clamp(0.0, 1.0).cpu()
        done += take

        if progress is not None:
            progress.update_absolute(done, b)

    return out


# ---------------------------------------------------------------------------
# 背景合成
# -------------------------------------------------------------------------

BACKGROUND_MODES = ["transparent", "white", "black", "green", "custom", "original"]
BACKGROUND_COLORS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "green": (0, 255, 0),
}


def parse_color(text: str, default: tuple[int, int, int] = (0, 255, 0)) -> tuple[int, int, int]:
    """支持 '#RRGGBB' / '#RGB' / 'r,g,b' / 'grass green' 之类的英文色名。"""
    if not text:
        return default
    value = text.strip()
    if value.startswith("#"):
        hexpart = value[1:]
        if len(hexpart) == 3:
            hexpart = "".join(ch * 2 for ch in hexpart)
        if len(hexpart) == 6:
            try:
                return tuple(int(hexpart[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
            except ValueError:
                return default
        return default
    if "," in value:
        try:
            parts = [int(float(p.strip())) for p in value.split(",")[:3]]
            if len(parts) == 3:
                return tuple(max(0, min(255, p)) for p in parts)  # type: ignore[return-value]
        except ValueError:
            return default
        return default
    try:
        from PIL import ImageColor

        rgb = ImageColor.getrgb(value)
        return tuple(int(c) for c in rgb[:3])  # type: ignore[return-value]
    except Exception:
        return default


def composite_background(
    images: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    color: tuple[int, int, int] = (0, 255, 0),
) -> torch.Tensor:
    """按 alpha 把前景铺到指定背景上；transparent 等价于压在黑底（alpha 另由 MASK 输出）。"""
    rgb = images[..., :3].to(dtype=torch.float32)
    alpha = mask.unsqueeze(-1).to(dtype=torch.float32)

    if mode == "original":
        return rgb.clamp(0.0, 1.0)
    if mode == "transparent":
        return (rgb * alpha).clamp(0.0, 1.0)

    resolved = BACKGROUND_COLORS.get(mode)
    if resolved is None:
        resolved = color
    bg = torch.tensor(resolved, dtype=torch.float32).view(1, 1, 1, 3).div_(255.0)
    return (rgb * alpha + bg * (1.0 - alpha)).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# FFmpeg 封装
# -------------------------------------------------------------------------

def ffmpeg_binary(name: str = "ffmpeg") -> str:
    env = os.environ.get(name.upper() + "_BINARY") or os.environ.get("FFMPEG_BINARY")
    if env and os.path.isfile(env):
        return env
    found = shutil.which(name + ".exe") or shutil.which(name)
    if found:
        return found
    for candidate in _FALLBACK_FFMPEG:
        if name == "ffmpeg" and os.path.isfile(candidate):
            return candidate
    raise RuntimeError(
        f"未找到 {name}。透明视频（WebM alpha）与音轨封装需要 ffmpeg/ffprobe，"
        "请安装 ffmpeg 并加入 PATH，或设置环境变量 FFMPEG_BINARY。"
    )


def _fps_arg(fps: float) -> str:
    value = Fraction(float(fps) or 25.0).limit_denominator(1001)
    return f"{value.numerator}/{value.denominator}"


class RawVideoWriter:
    """把 RGB/RGBA 帧直接管道给 ffmpeg 编码。"""

    def __init__(self, path: str, width: int, height: int, fps: float, alpha: bool, crf: int = 20):
        self.path = path
        self.alpha = alpha
        cmd = [ffmpeg_binary("ffmpeg"), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgba" if alpha else "rgb24",
               "-s:v", f"{width}x{height}", "-r", _fps_arg(fps), "-i", "-", "-an"]
        if alpha:
            cmd += ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(int(crf)),
                    "-pix_fmt", "yuva420p", "-auto-alt-ref", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(crf)),
                    "-pix_fmt", "yuv420p"]
        cmd.append(path)
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        expected = 4 if self.alpha else 3
        if frame.ndim != 3 or frame.shape[2] != expected:
            raise ValueError(f"期望帧形状 [H,W,{expected}]，实际 {frame.shape}")
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg 输入管道已关闭")
        self.process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        code = self.process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg 编码失败（退出码 {code}）：{self.path}")


def write_wav(audio: dict, path: str) -> str:
    """把 ComfyUI AUDIO（waveform [C,T] 或 [B,C,T]）写成 16bit PCM WAV。"""
    waveform = audio.get("waveform")
    if waveform is None:
        raise ValueError("audio 缺少 waveform")
    wav = waveform.detach().float().cpu()
    if wav.ndim == 3:
        wav = wav[0]
    if wav.ndim != 2:
        raise ValueError(f"waveform 维度异常：{tuple(wav.shape)}")
    channels, _ = wav.shape
    sample_rate = int(audio.get("sample_rate") or 44100)
    pcm = (wav.clamp(-1.0, 1.0).transpose(0, 1).numpy() * 32767.0).round().astype(np.int16)

    with wave.open(path, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


def mux_audio(video_path: str, audio_path: str, output_path: str) -> bool:
    codec = "libopus" if output_path.lower().endswith(".webm") else "aac"
    cmd = [ffmpeg_binary("ffmpeg"), "-y", "-loglevel", "error",
           "-i", video_path, "-i", audio_path,
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", codec, "-shortest", output_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[BEN3] 音轨封装失败，保留无音轨版本：{result.stderr.strip()[:400]}")
        return False
    return True


# ---------------------------------------------------------------------------
# 视频处理
# -------------------------------------------------------------------------

def process_video_components(
    engine: BEN3,
    images: torch.Tensor,
    audio: dict | None,
    fps: float,
    output_dir: str,
    filename_prefix: str,
    mode: str,
    color: tuple[int, int, int],
    chunk_size: int,
    crf: int,
    keep_audio: bool,
    progress=None,
) -> tuple[str, str, str]:
    """处理已解码的视频帧张量，输出文件。返回 (绝对路径, 文件名, 子目录)。"""
    frames = images if images.ndim == 4 else images.unsqueeze(0)
    n, h, w = frames.shape[0], frames.shape[1], frames.shape[2]
    alpha_out = mode == "transparent"

    full_folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, output_dir, w, h
    )
    ext = "webm" if alpha_out else "mp4"
    video_path = os.path.join(full_folder, f"{name}_{counter:05}_.{ext}")

    mask = predict_masks(engine, frames, chunk_size=chunk_size, progress=progress)
    rgb_u8 = (
        frames[..., :3].detach().float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    )
    mask_u8 = mask.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()

    writer = RawVideoWriter(video_path, w, h, fps, alpha=alpha_out, crf=crf)
    try:
        for index in range(n):
            if alpha_out:
                writer.write(np.dstack((rgb_u8[index], mask_u8[index])))
            else:
                composited = composite_background(
                    frames[index:index + 1].float(), mask[index:index + 1].float(), mode, color
                )[0]
                writer.write(
                    composited.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
                )
    finally:
        writer.close()

    if keep_audio and audio is not None:
        wav_path = video_path[:-len(ext)] + ".tmp.wav"
        muxed_path = video_path[:-len(ext)] + ".tmp." + ext
        try:
            write_wav(audio, wav_path)
            if mux_audio(video_path, wav_path, muxed_path):
                os.replace(muxed_path, video_path)
        except Exception as exc:
            print(f"[BEN3] 音轨处理跳过：{exc}")
        finally:
            for tmp in (wav_path, muxed_path):
                if os.path.isfile(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

    return video_path, os.path.basename(video_path), subfolder


def composite_video_tensor(
    engine: BEN3,
    images: torch.Tensor,
    mode: str,
    color: tuple[int, int, int],
    chunk_size: int,
    progress=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """逐帧抠像并按纯色底合成，返回 (合成帧 [N,H,W,3], mask [N,H,W])，不落盘。"""
    frames = images if images.ndim == 4 else images.unsqueeze(0)
    n = frames.shape[0]
    mask = predict_masks(engine, frames, chunk_size=chunk_size, progress=progress)
    composited = torch.empty((n, frames.shape[1], frames.shape[2], 3), dtype=torch.float32)
    for index in range(n):
        composited[index] = composite_background(
            frames[index:index + 1].float(), mask[index:index + 1].float(), mode, color
        )[0].clamp(0.0, 1.0)
    return composited, mask
