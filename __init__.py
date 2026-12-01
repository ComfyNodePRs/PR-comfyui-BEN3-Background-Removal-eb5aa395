"""comfyui-BEN3-Background-Removal

BEN3 (Background Erase Network) 的 ComfyUI 封装：图片 / 视频去背景。
上游：https://github.com/PramaLLC/BEN3 · 权重：https://huggingface.co/PramaLLC/BEN3
"""

import os

import folder_paths

# 把 ComfyUI/models/ben3 注册为模型目录，界面上权重文件名可下拉选择。
_BEN3_DIR = os.path.join(folder_paths.models_dir, "ben3")
os.makedirs(_BEN3_DIR, exist_ok=True)
folder_paths.add_model_folder_path("ben3", _BEN3_DIR)

from .nodes import BEN3Extension, comfy_entrypoint  # noqa: E402

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = None

__all__ = ["BEN3Extension", "comfy_entrypoint", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
