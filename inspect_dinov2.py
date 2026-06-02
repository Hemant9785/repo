import torch
from transformers import AutoImageProcessor, Dinov2Model

model_id = "facebook/dinov2-small"
print("--- Loading DINOv2 Model & Image Processor ---")
image_processor = AutoImageProcessor.from_pretrained(model_id)
vision_model = Dinov2Model.from_pretrained(model_id)

print("Vision model type:", type(vision_model))
print("Number of parameters:", sum(p.numel() for p in vision_model.parameters()))
print("Hidden dimension:", vision_model.config.hidden_size)

# Create dummy input: Batch size = 2, channels = 3, height/width = 224 (DINOv2 default)
pixel_values = torch.randn(2, 3, 224, 224)
print("\n--- Running Forward Pass ---")
with torch.no_grad():
    vision_outputs = vision_model(pixel_values)

print("vision_outputs keys:", vision_outputs.keys())
print("last_hidden_state shape:", vision_outputs.last_hidden_state.shape)
print("pooler_output shape:", vision_outputs.pooler_output.shape if 'pooler_output' in vision_outputs else "None")
