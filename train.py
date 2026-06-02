import os
import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")
import re
import json
import argparse
import math
from PIL import Image
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig
from peft import LoraConfig, get_peft_model, PeftModel

from tqdm import tqdm

class Tee(object):
    def __init__(self, filename):
        self.file = open(filename, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def isatty(self):
        return self.stdout.isatty()

# Mock missing docstring in transformers 5.9.0 just in case
import transformers.models.idefics3.modeling_idefics3 as mod
if not hasattr(mod, 'IDEFICS3_INPUTS_DOCSTRING'):
    mod.IDEFICS3_INPUTS_DOCSTRING = ""

from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration
from smolvlm.model.processing_smollmm import SmolLMMProcessor

# Global variables for the custom tokenizer
LOCATION_TOKENS = [f"<loc_{i}>" for i in range(1000)]

def parse_predicted_box(text):
    tokens = re.findall(r"<loc_(\d+)>", text)
    if len(tokens) >= 4:
        try:
            x1 = int(tokens[0])
            y1 = int(tokens[1])
            x2 = int(tokens[2])
            y2 = int(tokens[3])
            return x1, y1, x2, y2
        except ValueError:
            pass
    return None

def compute_iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    ix1 = max(x1_1, x1_2)
    iy1 = max(y1_1, y1_2)
    ix2 = min(x2_1, x2_2)
    iy2 = min(y2_1, y2_2)
    
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection_area = iw * ih
    
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area
    
    if union_area <= 0:
        return 0.0
    return intersection_area / union_area

class UIValidationDataset(Dataset):
    def __init__(self, csv_path, images_dir, num_samples=None):
        self.df = pd.read_csv(csv_path)
        if num_samples is not None:
            self.df = self.df.head(num_samples)
        self.images_dir = images_dir
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row["image_id"]
        question = row["questions"]
        width = int(row["image_width"])
        height = int(row["image_height"])
        top = int(row["top"])
        left = int(row["left"])
        right = int(row["right"])
        bottom = int(row["bottom"])
        
        # Bounding box normalization and clamping between 0 and 999
        norm_x1 = min(999, max(0, round((left / width) * 999)))
        norm_y1 = min(999, max(0, round((top / height) * 999)))
        norm_x2 = min(999, max(0, round((right / width) * 999)))
        norm_y2 = min(999, max(0, round((bottom / height) * 999)))
        
        box_str = f"<loc_{norm_x1}><loc_{norm_y1}><loc_{norm_x2}><loc_{norm_y2}>"
        
        img_path = os.path.join(self.images_dir, f"{image_id}.png")
        image = Image.open(img_path).convert("RGB")
        
        return {
            "image": image,
            "question": question,
            "box_str": box_str,
            "raw_box": (left, top, right, bottom),
            "norm_box": (norm_x1, norm_y1, norm_x2, norm_y2),
            "width": width,
            "height": height
        }

def make_collate_fn(processor, tokenizer, bbox=1):
    def collate_fn(batch):
        images = []
        texts = []
        
        for item in batch:
            image = item["image"]
            question = item["question"]
            box_str = item["box_str"]
            
            if bbox == 1:
                prompt = f"User: <image> {question}\nAssistant: "
                full_text = prompt + box_str
            else:
                prompt = f"User: <image> {box_str}\nAssistant: "
                full_text = prompt + question
                
            images.append([image])
            texts.append(full_text)
            
        inputs = processor(images=images, text=texts, padding=True, return_tensors="pt")
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        labels = input_ids.clone()
        
        # Mask the prompt and padding for each item
        for i, item in enumerate(batch):
            question = item["question"]
            box_str = item["box_str"]
            if bbox == 1:
                prompt = f"User: <image> {question}\nAssistant: "
            else:
                prompt = f"User: <image> {box_str}\nAssistant: "
            prompt_inputs = processor(images=[[item["image"]]], text=[prompt], return_tensors="pt")
            prompt_len = prompt_inputs["input_ids"].shape[1]
            
            # Mask prompt
            labels[i, :prompt_len] = -100
            # Mask padding
            labels[i, attention_mask[i] == 0] = -100
            
        inputs["labels"] = labels
        inputs["metadata"] = batch
        return inputs
    return collate_fn

def setup_model_and_tokenizer(model_id, device):
    print("Loading configuration...")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    
    print("Loading model from pretrained...")
    model = SmolVLMForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True,
        ignore_mismatched_sizes=True
    ).to(device)
    
    # Restore DINOv2-small weights to avoid NaNs
    print("Restoring clean DINOv2-small weights...")
    from transformers import Dinov2Model
    dinov2_small_clean = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device)
    model.model.vision_model.load_state_dict(dinov2_small_clean.state_dict())
    
    print("Loading processor...")
    processor = SmolLMMProcessor.from_pretrained(model_id)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right" # standard for causal LM training
    
    # Expand vocabulary for location tokens
    print("Expanding vocabulary with 1000 location tokens...")
    old_vocab_size = len(tokenizer)
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": LOCATION_TOKENS})
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    new_vocab_size = len(tokenizer)
    
    print(f"Old Vocab Size: {old_vocab_size}")
    print(f"New Vocab Size: {new_vocab_size}")
    print(f"Embedding matrix shape: {model.get_input_embeddings().weight.shape}")
    if hasattr(model, "lm_head"):
        print(f"LM head shape: {model.lm_head.weight.shape}")
        
    # Verify token splitting
    test_token = tokenizer.encode("<loc_481>", add_special_tokens=False)
    assert len(test_token) == 1, f"Verification failed! Special token '<loc_481>' split into: {test_token}"
    print("Verification success: Special tokens do not split.")
    
    return model, processor, tokenizer

def configure_peft(model):
    print("Configuring PEFT/LoRA...")
    
    # Freeze DINOv2 vision model parameters
    for p in model.model.vision_model.parameters():
        p.requires_grad = False
        
    # Dynamically find text model target modules
    target_modules = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "text_model" in name:
            for target in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                if name.endswith(target):
                    target_modules.append(name)
                    
    print(f"LoRA Target Modules: {len(target_modules)} modules found.")
    
    # LoRA Config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )
    
    model = get_peft_model(model, peft_config)
    
    # Make sure Projector (connector) remains trainable
    projector_found = False
    for name, module in model.named_modules():
        if "connector" in name:
            for p in module.parameters():
                p.requires_grad = True
            projector_found = True
            
    assert projector_found, "Projector (connector) not found in model named modules!"
        
    # Parameter Report
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = (trainable_params / total_params) * 100 if total_params > 0 else 0
    
    print("\n=============================================")
    print("        TRAINABLE PARAMETER REPORT           ")
    print("=============================================")
    print(f"Total Parameters:     {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Trainable Percentage: {trainable_pct:.4f}%")
    
    vision_model = None
    connector = None
    for name, module in model.named_modules():
        if name.endswith("vision_model"):
            vision_model = module
        elif name.endswith("connector"):
            connector = module
            
    assert vision_model is not None, "Vision model not found!"
    assert connector is not None, "Connector (projector) not found!"
    
    trainable_vision_params = sum(p.numel() for p in vision_model.parameters() if p.requires_grad)
    trainable_projector_params = sum(p.numel() for p in connector.parameters() if p.requires_grad)
    
    print(f"Trainable Vision params:    {trainable_vision_params}")
    print(f"Trainable Projector params: {trainable_projector_params:,}")
    print("=============================================\n")
    
    assert trainable_vision_params == 0, "Vision encoder parameters must be frozen!"
    assert trainable_projector_params > 0, "Projector parameters must be trainable!"
    
    return model

def compute_running_metrics_from_logits(logits, labels, metadata, tokenizer):
    """
    Compute IoU from teacher-forced logits.

    Key: in a causal LM, logits[t] predicts the token at position t+1.
    So to get the model's prediction FOR label position t, we read logits[t-1],
    i.e. we shift the predictions left by one before applying the label mask.
    """
    batch_size = logits.shape[0]
    ious = []

    # argmax over vocab → predicted token ids, shape [B, T]
    preds = torch.argmax(logits, dim=-1)

    for i in range(batch_size):
        item_labels = labels[i]         # shape [T]
        item_preds  = preds[i]          # shape [T]  — preds[t] predicts label[t+1]

        # Shift: preds[:-1] aligns with labels[1:]
        shifted_preds  = item_preds[:-1]       # predictions for positions 1..T
        shifted_labels = item_labels[1:]       # actual labels at positions 1..T

        target_mask   = shifted_labels != -100
        target_preds  = shifted_preds[target_mask]

        pred_text     = tokenizer.decode(target_preds, skip_special_tokens=False)
        pred_box_norm = parse_predicted_box(pred_text)
        item_meta     = metadata[i]

        if pred_box_norm:
            pred_x1 = (pred_box_norm[0] / 999) * item_meta["width"]
            pred_y1 = (pred_box_norm[1] / 999) * item_meta["height"]
            pred_x2 = (pred_box_norm[2] / 999) * item_meta["width"]
            pred_y2 = (pred_box_norm[3] / 999) * item_meta["height"]
            pred_box_pixel = (pred_x1, pred_y1, pred_x2, pred_y2)
            iou = compute_iou(pred_box_pixel, item_meta["raw_box"])
        else:
            iou = 0.0

        ious.append(iou)

    return ious

def evaluate_model(model, dataloader, processor, tokenizer, device, bbox=1):
    model.eval()
    all_ious = []
    results = []
    
    base_model = model.module if hasattr(model, "module") else model
    model_dtype = base_model.dtype
    
    with torch.no_grad():
        for batch in dataloader:
            metadata = batch["metadata"]
            
            for i, item in enumerate(metadata):
                if bbox == 1:
                    prompt = f"User: <image> {item['question']}\nAssistant: "
                else:
                    prompt = f"User: <image> {item['box_str']}\nAssistant: "
                    
                prompt_inputs = processor(images=[[item["image"]]], text=[prompt], return_tensors="pt")
                item_input_ids = prompt_inputs["input_ids"].to(device)
                item_pixel_values = prompt_inputs["pixel_values"].to(device, dtype=model_dtype)
                
                generated_ids = base_model.generate(
                    input_ids=item_input_ids,
                    pixel_values=item_pixel_values,
                    max_new_tokens=15 if bbox == 1 else 30,
                    do_sample=False
                )
                
                gen_tokens = generated_ids[0, item_input_ids.shape[1]:]
                
                if bbox == 1:
                    pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
                    pred_box_norm = parse_predicted_box(pred_text)
                    
                    if pred_box_norm:
                        pred_x1 = (pred_box_norm[0] / 999) * item["width"]
                        pred_y1 = (pred_box_norm[1] / 999) * item["height"]
                        pred_x2 = (pred_box_norm[2] / 999) * item["width"]
                        pred_y2 = (pred_box_norm[3] / 999) * item["height"]
                        pred_box_pixel = (pred_x1, pred_y1, pred_x2, pred_y2)
                        
                        iou = compute_iou(pred_box_pixel, item["raw_box"])
                    else:
                        pred_box_pixel = None
                        iou = 0.0
                        
                    all_ious.append(iou)
                    results.append({
                        "question": item["question"],
                        "gt_box": item["raw_box"],
                        "pred_box": pred_box_pixel,
                        "pred_text": pred_text,
                        "iou": iou
                    })
                else:
                    pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                    exact_match = 1.0 if pred_text.lower() == item["question"].lower() else 0.0
                    all_ious.append(exact_match)
                    results.append({
                        "box_str": item["box_str"],
                        "gt_text": item["question"],
                        "pred_text": pred_text,
                        "em": exact_match
                    })
                
    mean_metric = sum(all_ious) / len(all_ious) if all_ious else 0.0
    if bbox == 1:
        iou_at_20 = sum(1 for i in all_ious if i > 0.20) / len(all_ious) * 100 if all_ious else 0.0
        iou_at_50 = sum(1 for i in all_ious if i > 0.50) / len(all_ious) * 100 if all_ious else 0.0
        return mean_metric, iou_at_20, iou_at_50, results
    else:
        return mean_metric, 0.0, 0.0, results

# ─── ScreenSpot benchmark ────────────────────────────────────────────────────

@torch.no_grad()
def benchmark_screenspot(model, processor, tokenizer, device, parquet_dir,
                         max_new_tokens=16, num_samples=None):
    """
    Run ScreenSpot benchmark directly from the parquet files in `parquet_dir`.
    GT bbox is stored as normalised 0-1 ratios (x1,y1,x2,y2).
    Model predicts 0-999 normalised tokens -> convert to 0-1 for comparison.
    Metrics:
      - Point-in-box accuracy: centre of predicted box falls inside GT box.
      - IoU@50 (secondary).
    Results are split by data_type (icon / text) and reported overall.
    """
    import io
    import glob
    import pandas as pd

    parquet_files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not parquet_files:
        print(f"[ScreenSpot] No parquet files found in {parquet_dir}")
        return {}

    print(f"\n[ScreenSpot] Loading {len(parquet_files)} parquet shard(s) from {parquet_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)

    if num_samples is not None:
        df = df.head(num_samples)

    model_to_use = model.module if hasattr(model, "module") else model
    model_dtype  = model_to_use.dtype

    stats = {"icon": {"total": 0, "point_hit": 0, "iou50": 0},
             "text": {"total": 0, "point_hit": 0, "iou50": 0}}

    print(f"[ScreenSpot] Benchmarking {len(df)} samples...")
    bar = tqdm(df.iterrows(), total=len(df), desc="ScreenSpot", leave=True)

    for _, row in bar:
        instruction = str(row["instruction"])
        dtype       = str(row["data_type"])       # "icon" or "text"
        bbox        = row["bbox"]                  # array-like [x1,y1,x2,y2] in 0-1
        gt_x1, gt_y1 = float(bbox[0]), float(bbox[1])
        gt_x2, gt_y2 = float(bbox[2]), float(bbox[3])

        # Load image from parquet bytes
        img_bytes = row["image"]["bytes"]
        if img_bytes is None:
            continue
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            continue

        prompt = f"User: <image> {instruction}\nAssistant: "
        inputs = processor(images=[[image]], text=[prompt], return_tensors="pt")
        input_ids      = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        pixel_values   = inputs["pixel_values"].to(device, dtype=model_dtype)

        generated = model_to_use.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        new_tokens = generated[0][input_ids.shape[1]:]
        raw_text   = tokenizer.decode(new_tokens, skip_special_tokens=False).strip()

        pred_norm = parse_predicted_box(raw_text)  # (nx1,ny1,nx2,ny2) in 0-999
        key = dtype if dtype in stats else "text"
        stats[key]["total"] += 1

        if pred_norm is None:
            continue

        # Convert predicted 0-999 -> 0-1
        px1 = pred_norm[0] / 999
        py1 = pred_norm[1] / 999
        px2 = pred_norm[2] / 999
        py2 = pred_norm[3] / 999

        # Point-in-box: centre of predicted box must land inside GT box
        cx = (px1 + px2) / 2
        cy = (py1 + py2) / 2
        if gt_x1 <= cx <= gt_x2 and gt_y1 <= cy <= gt_y2:
            stats[key]["point_hit"] += 1

        # IoU@50
        ix1 = max(px1, gt_x1); iy1 = max(py1, gt_y1)
        ix2 = min(px2, gt_x2); iy2 = min(py2, gt_y2)
        iw  = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        union = (px2-px1)*(py2-py1) + (gt_x2-gt_x1)*(gt_y2-gt_y1) - inter
        iou   = inter / union if union > 0 else 0.0
        if iou >= 0.50:
            stats[key]["iou50"] += 1

    # Print results
    print("\n" + "=" * 55)
    print("  SCREENSPOT BENCHMARK RESULTS")
    print("=" * 55)
    total_all = point_all = iou50_all = 0
    for dtype, s in stats.items():
        n = s["total"]
        ph  = s["point_hit"] / n * 100 if n else 0.0
        i50 = s["iou50"]    / n * 100 if n else 0.0
        print(f"  {dtype.capitalize():<6}  N={n:4d}  Point-Acc={ph:5.1f}%  IoU@50={i50:5.1f}%")
        total_all  += n
        point_all  += s["point_hit"]
        iou50_all  += s["iou50"]
    if total_all:
        print(f"  {'Overall':<6}  N={total_all:4d}  Point-Acc={point_all/total_all*100:5.1f}%  "
              f"IoU@50={iou50_all/total_all*100:5.1f}%")
    print("=" * 55 + "\n")

    return {
        "icon_point_acc":    stats["icon"]["point_hit"] / stats["icon"]["total"] if stats["icon"]["total"] else 0.0,
        "text_point_acc":    stats["text"]["point_hit"] / stats["text"]["total"] if stats["text"]["total"] else 0.0,
        "overall_point_acc": point_all / total_all if total_all else 0.0,
        "overall_iou50":     iou50_all  / total_all if total_all else 0.0,
    }


def train_pipeline():
    parser = argparse.ArgumentParser(description="PEFT Training Pipeline for SmolVLM UI Grounding")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file containing training stages")
    parser.add_argument("--overfit", action="store_true", help="Run in overfit mode (10 samples, 30 epochs)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples for training")
    parser.add_argument("--eval_steps", type=int, default=5, help="Every N steps print running metrics")
    parser.add_argument("--save_dir", type=str, default="data/checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save checkpoints and logs")
    parser.add_argument("--screenspot", type=str, default=None,
                        help="Path to folder containing ScreenSpot parquet files "
                             "(e.g. data/screenspot/). If given, runs benchmark after every epoch.")
    parser.add_argument("--screenspot-samples", type=int, default=None,
                        help="Cap the number of ScreenSpot rows to evaluate (useful for quick checks)")
    
    args = parser.parse_args()
    
    output_dir = args.output_dir if args.output_dir else args.save_dir
    os.makedirs(output_dir, exist_ok=True)
    
    original_stdout = sys.stdout
    log_path = os.path.join(output_dir, "train.log")
    sys.stdout = Tee(log_path)
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        # 1) Setup Model, Processor, Tokenizer
        model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
        model, processor, tokenizer = setup_model_and_tokenizer(model_id, device)
        
        # 2) PEFT Configuration
        model = configure_peft(model)
        
        # Wrap model with DataParallel if multiple GPUs are available
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs with DataParallel!")
            model = nn.DataParallel(model)
            
        # Setup configuration stages
        if args.config:
            import json
            with open(args.config, 'r') as f:
                stages = json.load(f)
            print(f"Loaded config from {args.config} containing {len(stages)} stages.")
        else:
            # Default single stage
            stages = [{
                "csv_file": "data/web-single_data.csv",
                "epochs": args.epochs,
                "bbox": 1
            }]
            
        images_dir = "data/images"
        model_dtype = model.module.dtype if hasattr(model, "module") else model.dtype
        
        checkpoint_counter = 1
        
        # Outer loop for training stages
        for stage_idx, stage in enumerate(stages):
            stage_num = stage_idx + 1
            csv_path = stage["csv_file"]
            bbox = stage.get("bbox", 1)
            
            if args.overfit:
                print(f"\n=======================================================")
                print(f"  STAGE {stage_num}/{len(stages)}: {csv_path} (BBox: {bbox}) [OVERFIT]")
                print(f"=======================================================")
                epochs = 10
                num_samples = 10
            else:
                epochs = stage.get("epochs", args.epochs)
                num_samples = stage.get("num_samples", args.num_samples)
                print(f"\n=======================================================")
                print(f"  STAGE {stage_num}/{len(stages)}: {csv_path} (BBox: {bbox}) [{num_samples} samples, {epochs} epochs]")
                print(f"=======================================================")
                
            dataset = UIValidationDataset(csv_path, images_dir, num_samples=num_samples)
            print(f"Loaded dataset for Stage {stage_num}: {len(dataset)} samples")

            if args.overfit:
                print(dataset)
            
            # Split training and validation if not overfitting``
            if args.overfit:
                train_dataset = dataset
                val_dataset = dataset
            else:
                # 80/20 train/val split from the loaded samples
                train_size = int(0.8 * len(dataset))
                val_size = len(dataset) - train_size
                train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
                
            collate_fn = make_collate_fn(processor, tokenizer, bbox=bbox)
            train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
            val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            
            # Training loop for this stage
            print("Starting training loop...")
            for epoch in range(1, epochs + 1):
                model.train()
                epoch_loss = 0.0
                step_count = 0
                all_train_ious = []
                
                # Wrapping with tqdm progress bar
                progress_bar = tqdm(train_dataloader, desc=f"Stage {stage_num}/{len(stages)} Epoch {epoch}/{epochs}")
                for step, batch in enumerate(progress_bar):
                    optimizer.zero_grad()
                    
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    pixel_values = batch["pixel_values"].to(device, dtype=model_dtype)
                    labels = batch["labels"].to(device)
                    metadata = batch["metadata"]
                    
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        labels=labels
                    )
                    
                    loss = outputs.loss.mean()
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    step_count += 1
                    
                    progress_bar.set_postfix(loss=f"{loss.item():.4f}")
                    
                    # Compute running metrics (only for bbox=1)
                    if bbox == 1:
                        with torch.no_grad():
                            step_ious = compute_running_metrics_from_logits(outputs.logits, labels, metadata, tokenizer)
                            all_train_ious.extend(step_ious)
                            
                    # Running printout every args.eval_steps
                    if step_count % args.eval_steps == 0 or step_count == len(train_dataloader):
                        if bbox == 1:
                            running_mean_iou = sum(all_train_ious) / len(all_train_ious)
                            running_iou_20 = sum(1 for i in all_train_ious if i > 0.20) / len(all_train_ious) * 100
                            running_iou_50 = sum(1 for i in all_train_ious if i > 0.50) / len(all_train_ious) * 100
                            print(f"Epoch {epoch} | Step {step_count} | Loss: {loss.item():.4f} | "
                                  f"Mean IoU: {running_mean_iou:.4f} | IoU@20: {running_iou_20:.1f}% | IoU@50: {running_iou_50:.1f}%")
                        else:
                            print(f"Epoch {epoch} | Step {step_count} | Loss: {loss.item():.4f}")
                            
                # Epoch metrics
                mean_train_loss = epoch_loss / step_count
                
                # Validation Evaluation
                mean_val_metric, val_metric_20, val_metric_50, val_results = evaluate_model(
                    model, val_dataloader, processor, tokenizer, device, bbox=bbox
                )
                
                print(f"\n================ Epoch {epoch} Summary ================")
                print(f"Train Loss:       {mean_train_loss:.4f}")
                if bbox == 1:
                    mean_train_iou = sum(all_train_ious) / len(all_train_ious) if all_train_ious else 0.0
                    print(f"Train Mean IoU:   {mean_train_iou:.4f}")
                    print(f"Val Mean IoU:     {mean_val_metric:.4f}")
                    print(f"Val IoU@20:       {val_metric_20:.1f}%")
                    print(f"Val IoU@50:       {val_metric_50:.1f}%")
                else:
                    print(f"Val Mean EM:      {mean_val_metric:.4f}")
                    print("Samples:")
                    for sample in val_results[:3]:
                        print(f"  Box: {sample['box_str']}")
                        print(f"  GT:  {sample['gt_text']}")
                        print(f"  Gen: {sample['pred_text']}")
                print("=======================================================\n")

                # ── ScreenSpot benchmark (if requested) ──
                if args.screenspot:
                    benchmark_screenspot(
                        model, processor, tokenizer, device,
                        parquet_dir=args.screenspot,
                        num_samples=args.screenspot_samples,
                    )
                
                # Save checkpoint for this epoch if not in overfit mode
                if not args.overfit:
                    epoch_checkpoint_path = os.path.join(output_dir, f"checkpoint{checkpoint_counter}")
                    print(f"Saving PEFT checkpoint for Epoch {epoch} to: {epoch_checkpoint_path}")
                    model_to_save = model.module if hasattr(model, "module") else model
                    model_to_save.save_pretrained(epoch_checkpoint_path)
                    processor.save_pretrained(epoch_checkpoint_path)
                    checkpoint_counter += 1
                
            # Save checkpoint for this stage if not in overfit mode
            if not args.overfit:
                stage_checkpoint_path = os.path.join(output_dir, f"stage_{stage_num}_checkpoint")
                print(f"Saving PEFT checkpoint for Stage {stage_num} to: {stage_checkpoint_path}")
                model_to_save = model.module if hasattr(model, "module") else model
                model_to_save.save_pretrained(stage_checkpoint_path)
                processor.save_pretrained(stage_checkpoint_path)
            
        # Save final checkpoint
        final_checkpoint_path = os.path.join(output_dir, "final_peft_checkpoint")
        print(f"\nSaving final PEFT checkpoint to: {final_checkpoint_path}")
        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(final_checkpoint_path)
        processor.save_pretrained(final_checkpoint_path)
        
        print("Training finished successfully!")
        
    finally:
        # Restore stdout
        sys.stdout = original_stdout

if __name__ == "__main__":
    train_pipeline()
