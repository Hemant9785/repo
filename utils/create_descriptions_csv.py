import os
import re
import json
import csv
import random

def create_descriptions_csv():
    json_path = "data/web-single__data.json"
    csv_out_path = "data/web-single_descriptions.csv"
    
    print(f"Reading JSON file: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    box_pattern = re.compile(r"<box>\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*</box>")
    
    fallback_descriptions = [
        "A button to submit the form.",
        "Clickable link to view more details.",
        "Input text field for user entry.",
        "Search bar to query items.",
        "Checkbox to agree to the terms.",
        "Social login shortcut button.",
        "A dropdown menu selector.",
        "Icon representing the close action.",
        "A navigation link to the home page.",
        "Image carousel slide control."
    ]
    
    csv_rows = []
    skipped_scroll = 0
    
    for entry in data:
        image_id = entry.get("image_id")
        thoughts = entry.get("thoughts", "").strip()
        image_size = entry.get("image_size", {})
        width = image_size.get("width")
        height = image_size.get("height")
        
        # Determine description text
        if thoughts:
            # Clean up thoughts text
            desc = f"UI element to {thoughts}"
        else:
            desc = random.choice(fallback_descriptions)
            
        for label in entry.get("actions_label", []):
            element = label.get("element")
            if not element:
                skipped_scroll += 1
                continue
                
            absolute = element.get("absolute")
            if not absolute:
                continue
                
            match = box_pattern.match(absolute)
            if match:
                left = int(match.group(1))
                top = int(match.group(2))
                right = int(match.group(3))
                bottom = int(match.group(4))
                
                csv_rows.append({
                    "image_id": image_id,
                    "questions": desc,
                    "image_width": width,
                    "image_height": height,
                    "top": top,
                    "left": left,
                    "right": right,
                    "bottom": bottom
                })
                
    print(f"Extracted {len(csv_rows)} rows (skipped {skipped_scroll} scroll actions)")
    
    # Save CSV
    headers = ["image_id", "questions", "image_width", "image_height", "top", "left", "right", "bottom"]
    print(f"Saving descriptions CSV to: {csv_out_path}")
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(csv_rows)
        
    print("Descriptions CSV creation completed successfully!")

if __name__ == "__main__":
    create_descriptions_csv()
