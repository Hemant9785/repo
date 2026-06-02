import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")

import torch
from PIL import Image

import transformers.models.idefics3.modeling_idefics3 as mod
mod.IDEFICS3_INPUTS_DOCSTRING = ""

from smolvlm.model.processing_smollmm import SmolLMMProcessor

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
processor = SmolLMMProcessor.from_pretrained(model_id)

image = Image.new("RGB", (224, 224), color="blue")
prompt = "User: <image> Describe this image.\nAssistant:"

inputs = processor(images=[[image]], text=[prompt], return_tensors="pt")
input_ids = inputs["input_ids"]

# Print the decoded tokens to see exactly what they look like
decoded = processor.tokenizer.batch_decode(input_ids)
print("Decoded prompt string:")
print(decoded[0])

print("\nTokenizer image token ID:", processor.tokenizer.convert_tokens_to_ids("<image>"))
print("Image token count in input_ids:", (input_ids == processor.tokenizer.convert_tokens_to_ids("<image>")).sum().item())
