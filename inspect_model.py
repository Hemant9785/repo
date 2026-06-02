import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")

# Monkey-patch IDEFICS3_INPUTS_DOCSTRING to handle newer transformers versions
import transformers.models.idefics3.modeling_idefics3 as mod
if not hasattr(mod, 'IDEFICS3_INPUTS_DOCSTRING'):
    mod.IDEFICS3_INPUTS_DOCSTRING = ""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"

print("--- Loading Configuration ---")
config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
print("Config class:", config.__class__.__name__)
print("Vision config:", config.vision_config)
print("Text config:", config.text_config)

print("\n--- Loading Model ---")
from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration
model = SmolVLMForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)

print("Model class:", model.__class__.__name__)
print("Base model class:", model.model.__class__.__name__)
print("Vision model attribute:", type(model.model.vision_model))
print("Connector attribute:", type(model.model.connector))
print("Text model attribute:", type(model.model.text_model))

print("\n--- Model Architecture ---")
print(model)
