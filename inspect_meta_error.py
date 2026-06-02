import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")

import torch
from transformers import AutoConfig, Dinov2Model, Dinov2Config
from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration

# Let's see if we can instantiate SmolVLMModel but load Dinov2 weights outside the meta context.
# Or if we can temporarily bypass the accelerate check.

# 1) What if we temporarily change the accelerate / transformers checks or flags?
import transformers
print("Accelerate version:", transformers.__version__)

# Let's test if we can instantiate it with standard Dinov2Model using a state dict loaded from pretrained.
# First, load the actual pretrained model.
print("\n--- Pre-loading DINOv2 ---")
pretrained_dinov2 = Dinov2Model.from_pretrained("facebook/dinov2-small")
print("Pretrained DINOv2 loaded successfully.")

# Let's see if we can do this in __init__ by copying from a pre-loaded instance,
# or by loading it inside a try/except or with empty weights context disabled.
