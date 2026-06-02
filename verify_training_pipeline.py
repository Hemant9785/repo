import os
import sys
sys.path.append(r"d:\smolvlm\smollm\vision\smolvlm2")
import re
import shutil
import torch
import pandas as pd
from PIL import Image
from transformers import AutoConfig
from peft import PeftModel

# Mock missing docstring in transformers 5.9.0 just in case
import transformers.models.idefics3.modeling_idefics3 as mod
if not hasattr(mod, 'IDEFICS3_INPUTS_DOCSTRING'):
    mod.IDEFICS3_INPUTS_DOCSTRING = ""

from smolvlm.model.modeling_smolvlm import SmolVLMForConditionalGeneration
from smolvlm.model.processing_smollmm import SmolLMMProcessor
from train import (
    UIValidationDataset,
    make_collate_fn,
    setup_model_and_tokenizer,
    configure_peft,
    parse_predicted_box,
    compute_iou,
    evaluate_model
)

def run_pipeline_verification():
    print("==================================================")
    print("    PIPELINE INTEGRATION & VALIDATION SUITE       ")
    print("==================================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    checks = {}
    failures = []
    verdict = "PASS"
    
    # -------------------------------------------------------------
    # Check 1: Dataset and CSV Loading
    # -------------------------------------------------------------
    print("\n--- Check 1: Dataset & CSV Loading ---")
    csv_path = "data/web-single_data.csv"
    images_dir = "data/images"
    try:
        df = pd.read_csv(csv_path)
        print(f"CSV loaded successfully. Total rows: {len(df)}")
        assert len(df) > 0, "CSV is empty!"
        assert all(col in df.columns for col in ["image_id", "questions", "image_width", "image_height", "top", "left", "right", "bottom"]), "Missing columns in CSV!"
        checks["Dataset & CSV Loading"] = "PASS"
    except Exception as e:
        checks["Dataset & CSV Loading"] = "FAIL"
        failures.append(f"Dataset Loading: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")
        
    # -------------------------------------------------------------
    # Check 2: Image Files Loading
    # -------------------------------------------------------------
    print("\n--- Check 2: Image Files Loading ---")
    try:
        first_img_id = df.iloc[0]["image_id"]
        img_path = os.path.join(images_dir, f"{first_img_id}.png")
        image = Image.open(img_path)
        print(f"Image {first_img_id}.png loaded successfully. Size: {image.size}")
        assert image.size[0] == int(df.iloc[0]["image_width"]), "Image width mismatch!"
        assert image.size[1] == int(df.iloc[0]["image_height"]), "Image height mismatch!"
        checks["Image Loading"] = "PASS"
    except Exception as e:
        checks["Image Loading"] = "FAIL"
        failures.append(f"Image Loading: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")

    # -------------------------------------------------------------
    # Setup Model & Tokenizer for subsequent checks
    # -------------------------------------------------------------
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    try:
        model, processor, tokenizer = setup_model_and_tokenizer(model_id, device)
        model = configure_peft(model)
        model.eval()
    except Exception as e:
        print(f"Failed to setup model/tokenizer/PEFT: {e}")
        verdict = "FAIL"
        failures.append(f"Setup Model/Tokenizer: {str(e)}")
        return

    # -------------------------------------------------------------
    # Check 3: Tokenizer Special Tokens Preservation
    # -------------------------------------------------------------
    print("\n--- Check 3: Tokenizer Special Tokens Check ---")
    try:
        # Check if tokenizer recognizes the special tokens and does not split them
        token_id = tokenizer.encode("<loc_500>", add_special_tokens=False)
        print(f"Encoding '<loc_500>' -> IDs: {token_id}")
        assert len(token_id) == 1, f"Token splitting error! '<loc_500>' split into: {token_id}"
        
        # Verify decoding
        decoded = tokenizer.decode(token_id, skip_special_tokens=False)
        print(f"Decoding ID {token_id} -> '{decoded}'")
        assert decoded == "<loc_500>", f"Decoding mismatch: '{decoded}' vs '<loc_500>'"
        
        checks["Tokenizer Special Tokens"] = "PASS"
    except Exception as e:
        checks["Tokenizer Special Tokens"] = "FAIL"
        failures.append(f"Tokenizer Special Tokens: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")

    # -------------------------------------------------------------
    # Check 4: Bounding Box Normalization
    # -------------------------------------------------------------
    print("\n--- Check 4: Bounding Box Normalization Check ---")
    try:
        test_dataset = UIValidationDataset(csv_path, images_dir, num_samples=1)
        sample = test_dataset[0]
        
        left, top, right, bottom = sample["raw_box"]
        width, height = sample["width"], sample["height"]
        
        # Manually compute
        norm_x1 = min(999, max(0, round((left / width) * 999)))
        norm_y1 = min(999, max(0, round((top / height) * 999)))
        norm_x2 = min(999, max(0, round((right / width) * 999)))
        norm_y2 = min(999, max(0, round((bottom / height) * 999)))
        
        expected_box = (norm_x1, norm_y1, norm_x2, norm_y2)
        assert sample["norm_box"] == expected_box, f"Normalization mismatch: {sample['norm_box']} vs {expected_box}"
        print(f"Pixel box {sample['raw_box']} normalized to {sample['norm_box']} successfully.")
        checks["Bounding Box Normalization"] = "PASS"
    except Exception as e:
        checks["Bounding Box Normalization"] = "FAIL"
        failures.append(f"Bounding Box Normalization: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")

    # -------------------------------------------------------------
    # Check 5: Forward Pass & Loss & Backward Pass
    # -------------------------------------------------------------
    print("\n--- Check 5: Forward, Loss & Backward Pass ---")
    try:
        # 5a) Test bbox = 1
        print("Testing bbox = 1 forward pass...")
        collate_fn_1 = make_collate_fn(processor, tokenizer, bbox=1)
        batch_1 = collate_fn_1([sample])
        
        input_ids_1 = batch_1["input_ids"].to(device)
        attention_mask_1 = batch_1["attention_mask"].to(device)
        pixel_values_1 = batch_1["pixel_values"].to(device, dtype=model.dtype)
        labels_1 = batch_1["labels"].to(device)
        
        model.train()
        outputs_1 = model(
            input_ids=input_ids_1,
            attention_mask=attention_mask_1,
            pixel_values=pixel_values_1,
            labels=labels_1
        )
        loss_1 = outputs_1.loss.mean()
        print(f"Loss (bbox=1) computed: {loss_1.item():.4f}")
        assert not torch.isnan(loss_1), "Loss (bbox=1) is NaN!"
        loss_1.backward()
        
        # 5b) Test bbox = 0
        print("Testing bbox = 0 forward pass...")
        collate_fn_0 = make_collate_fn(processor, tokenizer, bbox=0)
        batch_0 = collate_fn_0([sample])
        
        input_ids_0 = batch_0["input_ids"].to(device)
        attention_mask_0 = batch_0["attention_mask"].to(device)
        pixel_values_0 = batch_0["pixel_values"].to(device, dtype=model.dtype)
        labels_0 = batch_0["labels"].to(device)
        
        outputs_0 = model(
            input_ids=input_ids_0,
            attention_mask=attention_mask_0,
            pixel_values=pixel_values_0,
            labels=labels_0
        )
        loss_0 = outputs_0.loss.mean()
        print(f"Loss (bbox=0) computed: {loss_0.item():.4f}")
        assert not torch.isnan(loss_0), "Loss (bbox=0) is NaN!"
        loss_0.backward()
        
        print("Backward passes successfully completed.")
        
        # Verify gradient existence
        # Check a LoRA parameter and a projector parameter
        lora_param = None
        for name, param in model.named_parameters():
            if "lora" in name and param.requires_grad:
                lora_param = param
                break
        
        proj_param = None
        for name, module in model.named_modules():
            if "connector" in name:
                proj_param = next(module.parameters())
                break
        
        assert lora_param is not None, "No active LoRA parameters found!"
        assert lora_param.grad is not None, "LoRA parameters did not receive gradients!"
        assert proj_param.grad is not None, "Projector parameters did not receive gradients!"
        
        print(f"LoRA parameter gradient norm: {lora_param.grad.norm().item():.6f}")
        print(f"Projector parameter gradient norm: {proj_param.grad.norm().item():.6f}")
        
        checks["Forward/Loss/Backward"] = "PASS"
    except Exception as e:
        checks["Forward/Loss/Backward"] = "FAIL"
        failures.append(f"Forward/Loss/Backward: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")

    # -------------------------------------------------------------
    # Check 6: Checkpoint Save and Load
    # -------------------------------------------------------------
    print("\n--- Check 6: Checkpoint Save & Load ---")
    temp_dir = "./temp_verify_checkpoint"
    try:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            
        # Save PEFT adapter weights and processor
        print(f"Saving checkpoint to temporary folder: {temp_dir}")
        model.save_pretrained(temp_dir)
        processor.save_pretrained(temp_dir)
        
        # Re-load base model from pretrained
        print("Reloading base model to load adapter into...")
        base_model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            ignore_mismatched_sizes=True
        ).to(device)
        # Restore vision model weights
        from transformers import Dinov2Model
        dinov2_small_clean = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device)
        base_model.model.vision_model.load_state_dict(dinov2_small_clean.state_dict())
        base_model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        
        # Load PEFT weights
        print("Loading PEFT adapters...")
        loaded_model = PeftModel.from_pretrained(base_model, temp_dir).to(device)
        loaded_model.eval()
        
        # Verify location tokens exist in tokenizer config
        loaded_tokenizer = SmolLMMProcessor.from_pretrained(temp_dir).tokenizer
        test_enc = loaded_tokenizer.encode("<loc_500>", add_special_tokens=False)
        assert len(test_enc) == 1, f"Location tokens lost or split in loaded tokenizer! Encode returned: {test_enc}"
        print("Checkpoint save and load verified successfully.")
        
        checks["Checkpoint Save/Load"] = "PASS"
    except Exception as e:
        checks["Checkpoint Save/Load"] = "FAIL"
        failures.append(f"Checkpoint Save/Load: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")
    finally:
        # Cleanup temp files
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    # -------------------------------------------------------------
    # Check 7: Real Data Verification (Part 11)
    # -------------------------------------------------------------
    print("\n--- Check 7: Real Data Validation Run (20 Samples) ---")
    try:
        from torch.utils.data import DataLoader
        val_dataset = UIValidationDataset(csv_path, images_dir, num_samples=20)
        
        # Test bbox = 1 evaluation
        print("\nTesting evaluation with bbox = 1 (Grounding Mode):")
        collate_fn_1 = make_collate_fn(processor, tokenizer, bbox=1)
        val_dataloader_1 = DataLoader(val_dataset, batch_size=2, shuffle=False, collate_fn=collate_fn_1)
        mean_val_iou, val_iou_20, val_iou_50, val_results_1 = evaluate_model(
            model, val_dataloader_1, processor, tokenizer, device, bbox=1
        )
        print(f"Mean IoU: {mean_val_iou:.4f} | IoU@20: {val_iou_20:.1f}% | IoU@50: {val_iou_50:.1f}%")
        
        # Print a few samples
        for item in val_results_1[:3]:
            print(f"  Question: {item['question'][:35]:<35} | GT Box: {item['gt_box']} | Pred Box: {item['pred_box']} | IoU: {item['iou']:.4f}")
            
        # Test bbox = 0 evaluation
        print("\nTesting evaluation with bbox = 0 (Description Mode):")
        collate_fn_0 = make_collate_fn(processor, tokenizer, bbox=0)
        val_dataloader_0 = DataLoader(val_dataset, batch_size=2, shuffle=False, collate_fn=collate_fn_0)
        mean_em, _, _, val_results_0 = evaluate_model(
            model, val_dataloader_0, processor, tokenizer, device, bbox=0
        )
        print(f"Mean Exact Match: {mean_em:.4f}")
        
        # Print a few samples
        for item in val_results_0[:3]:
            print(f"  Box: {item['box_str']} | GT Text: {item['gt_text'][:35]:<35} | Pred Text: {item['pred_text']}")
            
        checks["Real Data 20-Sample Validation"] = "PASS"
    except Exception as e:
        checks["Real Data 20-Sample Validation"] = "FAIL"
        failures.append(f"Real Data 20-Sample Validation: {str(e)}")
        verdict = "FAIL"
        print(f"Result: FAIL - {e}")

    # Final summary report
    print("\n==================================================")
    print("                 FINAL REPORT                     ")
    print("==================================================")
    print(f"OVERALL STATUS: {verdict}")
    print("\nComponent Statuses:")
    for check_name, status in checks.items():
        print(f"  - {check_name:<30}: {status}")
    if verdict == "FAIL":
        print("\nFailures:")
        for fail in failures:
            print(f"  * {fail}")
    else:
        print("\nAll pipeline components successfully validated!")
    print("==================================================")

if __name__ == "__main__":
    run_pipeline_verification()
