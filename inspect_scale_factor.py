import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")

import transformers.models.idefics3.modeling_idefics3 as mod
mod.IDEFICS3_INPUTS_DOCSTRING = ""

import torch
from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
model = SmolVLMForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)

print("Scale factor in connector:", model.model.connector.scale_factor)
print("Config scale_factor:", getattr(model.config, "scale_factor", "not found"))
print("Config pixel_shuffle_factor:", getattr(model.config, "pixel_shuffle_factor", "not found"))
