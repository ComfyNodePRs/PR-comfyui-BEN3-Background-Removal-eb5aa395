"""comfyui-BEN3-Background-Removal

BEN3 (Background Erase Network) 的 ComfyUI 封装：图片 / 视频去背景。
上游：https://github.com/PramaLLC/BEN3 · 权重：https://huggingface.co/PramaLLC/BEN3

注意：这里不要再定义 NODE_CLASS_MAPPINGS（哪怕是空字典）。ComfyUI 的加载器看到该属性
存在就走 V1 节点分支并直接 return，会跳过下面的 comfy_entrypoint，导致节点一个都注册不上。
"""

from .nodes import BEN3Extension, comfy_entrypoint  # noqa: F401

__all__ = ["BEN3Extension", "comfy_entrypoint"]
