import os
import re
import json
import base64
import csv
import pyarrow.parquet as pq

def process_data():
    parquet_path = "data/web-single_images.parquet"
    json_path = "data/web-single__data.json"
    images_dir = "data/images"
    csv_path = "data/web-single_data.csv"
    
    # 1) Create images directory if it doesn't exist
    os.makedirs(images_dir, exist_ok=True)
    print(f"Created images directory: {images_dir}")
    
    # 2) Process Parquet file and save images
    print(f"Reading Parquet file: {parquet_path}")
    pf = pq.ParquetFile(parquet_path)
    
    saved_images_count = 0
    # Iterate in batches of 100 to optimize memory usage
    for batch in pf.iter_batches(batch_size=100):
        df = batch.to_pandas()
        for image_id, row in df.iterrows():
            base64_str = row["base64"]
            
            # Remove base64 header if present (e.g. data:image/png;base64,)
            if "," in base64_str:
                _, base64_data = base64_str.split(",", 1)
            else:
                base64_data = base64_str
                
            try:
                img_bytes = base64.b64decode(base64_data)
                img_path = os.path.join(images_dir, f"{image_id}.png")
                with open(img_path, "wb") as f:
                    f.write(img_bytes)
                saved_images_count += 1
            except Exception as e:
                print(f"Error saving image {image_id}: {e}")
                
    print(f"Successfully saved {saved_images_count} images to {images_dir}")
    
    # 3) Process JSON file and create CSV
    print(f"Reading JSON file: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    # Regular expression to match '<box>left, top, right, bottom</box>'
    box_pattern = re.compile(r"<box>\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*</box>")
    
    csv_rows = []
    skipped_scroll = 0
    
    for entry in data:
        image_id = entry.get("image_id")
        question = entry.get("question")
        image_size = entry.get("image_size", {})
        width = image_size.get("width")
        height = image_size.get("height")
        
        for label in entry.get("actions_label", []):
            element = label.get("element")
            if not element:
                # Scroll actions do not have elements/boxes; skip them as they cannot be mapped to top/left/right/bottom
                skipped_scroll += 1
                continue
                
            absolute = element.get("absolute")
            if not absolute:
                continue
                
            match = box_pattern.match(absolute)
            if match:
                # Mapping <box>left, top, right, bottom</box>
                left = int(match.group(1))
                top = int(match.group(2))
                right = int(match.group(3))
                bottom = int(match.group(4))
                
                csv_rows.append({
                    "image_id": image_id,
                    "questions": question,
                    "image_width": width,
                    "image_height": height,
                    "top": top,
                    "left": left,
                    "right": right,
                    "bottom": bottom
                })
                
    print(f"Processed JSON: Extracted {len(csv_rows)} bounding box rows (skipped {skipped_scroll} scroll actions)")
    
    # Save CSV
    headers = ["image_id", "questions", "image_width", "image_height", "top", "left", "right", "bottom"]
    print(f"Saving CSV file to: {csv_path}")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(csv_rows)
        
    print("Data processing completed successfully!")

if __name__ == "__main__":
    process_data()
