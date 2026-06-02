import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")

import torch
from transformers import AutoConfig, Dinov2Model

# Global cache loaded OUTSIDE of any meta device context
print("Pre-loading DINOv2 model...")
_dinov2_small_model = Dinov2Model.from_pretrained("facebook/dinov2-small")
print("DINOv2 loaded successfully.")

# Mock docstring
import transformers.models.idefics3.modeling_idefics3 as mod
if not hasattr(mod, 'IDEFICS3_INPUTS_DOCSTRING'):
    mod.IDEFICS3_INPUTS_DOCSTRING = ""

from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration

# Temporary override of SmolVLMModel.__init__ to test
from smolvlm.model.modeling_smolvlm import SmolVLMModel
from torch import nn

def custom_init(self, config):
    super(SmolVLMModel, self).__init__(config)
    # Use the globally pre-loaded DINOv2 model
    self.vision_model = _dinov2_small_model
    self.connector.modality_projection.proj = nn.Linear(6144, config.text_config.hidden_size, bias=False)
    self.image_seq_len = 16

# Apply monkey patch to SmolVLMModel for testing
SmolVLMModel.__init__ = custom_init

print("Loading SmolVLM model with pre-loaded DINOv2 and ignore_mismatched_sizes=True...")
model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
model = SmolVLMForConditionalGeneration.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=True,
    ignore_mismatched_sizes=True
)
print("SmolVLM model loaded successfully!")

# Check if model parameters are correctly sized
print("Vision Encoder Params:", sum(p.numel() for p in model.model.vision_model.parameters()))
print("Projector Params:", sum(p.numel() for p in model.model.connector.parameters()))
print("LLM Params:", sum(p.numel() for p in model.model.text_model.parameters()))
