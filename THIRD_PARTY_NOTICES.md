# Third-party notices

## ben3_arch.py

Derived from https://github.com/PramaLLC/BEN3 (`src/ben3/model.py`), MIT License,
Copyright (c) Prama LLC.

Local modifications only:
1. Removed the module-level `torch.set_float32_matmul_precision("highest")` call.
2. Added a state-dict key remap in `BEN3.__init__` so both `encoder.*` and
   `encoder.model.*` checkpoints load under transformers 4.x and 5.x.

## Model weights

`ben3.pth` is downloaded from https://huggingface.co/PramaLLC/BEN3 and is not
redistributed with this repository. See the model card for its license terms
(MIT, subject to applicable third-party licensing such as DINOv3).
