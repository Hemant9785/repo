import os
import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")
import re
import argparse

import torch
from PIL import Image, ImageDraw, ImageFont

# Mock missing docstring in transformers 5.9.0 just in case
import transformers.models.idefics3.modeling_idefics3 as mod
if not hasattr(mod, "IDEFICS3_INPUTS_DOCSTRING"):
    mod.IDEFICS3_INPUTS_DOCSTRING = ""

from transformers import AutoConfig, Dinov2Model
from peft import PeftModel

from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration
from smolvlm.model.processing_smollmm import SmolLMMProcessor

LOCATION_TOKENS = [f"<loc_{i}>" for i in range(1000)]


# ─── helpers ──────────────────────────────────────────────────────────────────

def parse_raw_box(text):
    """Return (x1, y1, x2, y2) in normalised 0-999 coords, or None."""
    tokens = re.findall(r"<loc_(\d+)>", text)
    if len(tokens) >= 4:
        try:
            return tuple(int(t) for t in tokens[:4])
        except ValueError:
            pass
    return None


def denorm(norm_val, dim_size):
    """Convert a 0-999 normalised coordinate to a pixel coordinate."""
    return round(norm_val / 999 * dim_size)


def draw_bbox(image: Image.Image, norm_box, color="red", width=3):
    """
    Draw a bounding box on a PIL image.
    norm_box: (norm_x1, norm_y1, norm_x2, norm_y2)  — values 0-999
    Returns a new PIL image with the box drawn.
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    x1, y1, x2, y2 = norm_box
    px1 = denorm(x1, W)
    py1 = denorm(y1, H)
    px2 = denorm(x2, W)
    py2 = denorm(y2, H)
    draw.rectangle([px1, py1, px2, py2], outline=color, width=width)
    return img, (px1, py1, px2, py2)


# ─── model loading ────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device):
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"

    print("Loading base model configuration...")
    AutoConfig.from_pretrained(model_id, trust_remote_code=True)

    print("Loading base model weights...")
    base_model = SmolVLMForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
    ).to(device)

    print("Restoring clean DINOv2-small weights...")
    dinov2 = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device)
    base_model.model.vision_model.load_state_dict(dinov2.state_dict())

    print("Loading processor / tokenizer from checkpoint...")
    processor = SmolLMMProcessor.from_pretrained(checkpoint_path)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"

    # Expand vocab with location tokens (must match training)
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": LOCATION_TOKENS})
    base_model.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    # Verify tokens are intact
    test_id = tokenizer.encode("<loc_500>", add_special_tokens=False)
    assert len(test_id) == 1, f"<loc_500> split into {test_id}"

    print("Loading PEFT adapters from checkpoint...")
    model = PeftModel.from_pretrained(base_model, checkpoint_path).to(device)
    model.eval()

    return model, processor, tokenizer


# ─── inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, processor, tokenizer, image: Image.Image, query: str, device: torch.device, max_new_tokens: int = 32):
    prompt = f"User: <image> {query}\nAssistant: "
    inputs = processor(images=[[image]], text=[prompt], return_tensors="pt")

    input_ids      = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    model_dtype    = model.module.dtype if hasattr(model, "module") else model.dtype
    pixel_values   = inputs["pixel_values"].to(device, dtype=model_dtype)

    gen_model = model.module if hasattr(model, "module") else model
    generated = gen_model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    # Strip the prompt tokens
    new_tokens = generated[0][input_ids.shape[1]:]
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=False).strip()
    return raw_text


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Grounding inference: predict a bounding box for a natural-language query on a screenshot."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the PEFT checkpoint directory (e.g. runs/test1/final_peft_checkpoint)")
    parser.add_argument("--image-id", required=True,
                        help="Image ID (filename without extension) in data/images/")
    parser.add_argument("--query", required=True,
                        help="Natural language instruction (e.g. 'Sign up via Facebook')")
    parser.add_argument("--images-dir", default="data/images",
                        help="Directory that contains the PNG screenshots")
    parser.add_argument("--output", default=None,
                        help="Where to save the annotated image (default: <image-id>_infer.png)")
    parser.add_argument("--max-new-tokens", type=int, default=32,
                        help="Maximum number of tokens to generate")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Load image ──
    img_path = os.path.join(args.images_dir, f"{args.image_id}.png")
    if not os.path.exists(img_path):
        print(f"ERROR: Image not found at {img_path}")
        sys.exit(1)
    image = Image.open(img_path).convert("RGB")
    W, H = image.size
    print(f"Loaded image: {img_path}  ({W}x{H})")

    # ── Load model ──
    model, processor, tokenizer = load_model(args.checkpoint, device)

    # ── Run inference ──
    print(f"\nQuery: {args.query}")
    raw_output = run_inference(model, processor, tokenizer, image, args.query, device, args.max_new_tokens)

    print("\n" + "=" * 50)
    print("RAW MODEL OUTPUT:")
    print(raw_output)
    print("=" * 50)

    # ── Parse & draw ──
    norm_box = parse_raw_box(raw_output)
    if norm_box is None:
        print("\nNo valid bounding box found in output. The model may not have generated <loc_*> tokens.")
        sys.exit(0)

    x1, y1, x2, y2 = norm_box
    print(f"\nNormalised box (0-999): x1={x1}  y1={y1}  x2={x2}  y2={y2}")

    annotated, pixel_box = draw_bbox(image, norm_box, color="red", width=3)
    px1, py1, px2, py2 = pixel_box
    print(f"Pixel box             : x1={px1}  y1={py1}  x2={px2}  y2={py2}")

    # ── Save ──
    output_path = args.output or f"{args.image_id}_infer.png"
    annotated.save(output_path)
    print(f"\nAnnotated image saved to: {output_path}")


if __name__ == "__main__":
    main()
