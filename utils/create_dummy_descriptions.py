import os
import re
import json
import csv
import random

def generate_random_description():
    verbs = [
        "click", "hover over", "double click", "type into", "select", 
        "check", "uncheck", "scroll to", "focus on", "press"
    ]
    elements = [
        "the sign-up button", "the search bar", "the checkbox", 
        "the dropdown menu", "the main headline link", "the social login shortcut", 
        "the help icon", "the user profile image", "the navigation tab", 
        "the submit form button", "the next page button", "the close icon", 
        "the price filter", "the settings gear", "the language selector"
    ]
    purposes = [
        "to proceed", "to view details", "to search products", 
        "to confirm choice", "to sign out", "to go back", 
        "to accept cookies", "to refresh page", "to load more", 
        "to apply changes", "to close the popup", "to open settings"
    ]
    
    verb = random.choice(verbs)
    elem = random.choice(elements)
    purp = random.choice(purposes)
    
    return f"UI element to {verb} {elem} {purp}"

def create_dummy_descriptions():
    json_path = "data/web-single__data.json"
    csv_out_path = "data/web-single_dummy_descriptions.csv"
    json_out_path = "data/web-single_dummy_descriptions.json"
    
    print(f"Reading JSON file: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    box_pattern = re.compile(r"<box>\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*</box>")
    
    csv_rows = []
    json_rows = []
    skipped_scroll = 0
    
    for entry in data:
        image_id = entry.get("image_id")
        image_size = entry.get("image_size", {})
        width = image_size.get("width")
        height = image_size.get("height")
        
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
                
                # Generate random description for testing
                desc = generate_random_description()
                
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
                
                json_rows.append({
                    "image_id": image_id,
                    "image_size": {
                        "width": width,
                        "height": height
                    },
                    "description": desc,
                    "bbox": {
                        "top": top,
                        "left": left,
                        "right": right,
                        "bottom": bottom
                    }
                })
                
    print(f"Extracted {len(csv_rows)} rows (skipped {skipped_scroll} scroll actions)")
    
    # Save CSV
    headers = ["image_id", "questions", "image_width", "image_height", "top", "left", "right", "bottom"]
    print(f"Saving dummy descriptions CSV to: {csv_out_path}")
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(csv_rows)
        
    # Save JSON
    print(f"Saving dummy descriptions JSON to: {json_out_path}")
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(json_rows, f, indent=4)
        
    print("Dummy descriptions creation completed successfully!")

if __name__ == "__main__":
    create_dummy_descriptions()
