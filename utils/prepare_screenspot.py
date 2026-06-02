"""
utils/prepare_screenspot.py

Reads the three ScreenSpot parquet shards, extracts images and
builds a benchmark CSV used by train.py --screenspot.

Usage (run from d:/smolvlm):
    python utils/prepare_screenspot.py
"""
import os
import io
import pandas as pd
from PIL import Image

PARQUET_DIR  = "data/screenspot"
IMAGE_OUT    = "data/screenspot/images"
CSV_OUT      = "data/screenspot/screenspot_bench.csv"
SHARDS       = [
    "test-00000-of-00003.parquet",
    "test-00001-of-00003.parquet",
    "test-00002-of-00003.parquet",
]

def main():
    os.makedirs(IMAGE_OUT, exist_ok=True)

    rows = []
    total_saved = 0
    total_skipped = 0

    for shard in SHARDS:
        path = os.path.join(PARQUET_DIR, shard)
        print(f"Reading {shard} ...", flush=True)
        df = pd.read_parquet(path)
        print(f"  {len(df)} rows", flush=True)

        for _, row in df.iterrows():
            file_name   = row["file_name"]
            bbox        = row["bbox"]          # [x1, y1, x2, y2] in 0-1
            instruction = row["instruction"]
            data_type   = row["data_type"]     # "icon" | "text"
            data_source = row["data_source"]

            img_save_path = os.path.join(IMAGE_OUT, file_name)

            # Save image if not already on disk
            if not os.path.exists(img_save_path):
                img_bytes = row["image"]["bytes"]
                if img_bytes is None:
                    total_skipped += 1
                    continue
                try:
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    img.save(img_save_path)
                    total_saved += 1
                except Exception as e:
                    print(f"  WARN: could not save {file_name}: {e}")
                    total_skipped += 1
                    continue

            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

            rows.append({
                "file_name":   file_name,
                "instruction": instruction,
                "data_type":   data_type,
                "data_source": data_source,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            })

    print(f"\nImages saved  : {total_saved}")
    print(f"Images skipped: {total_skipped}")
    print(f"Total CSV rows: {len(rows)}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(CSV_OUT, index=False)
    print(f"Benchmark CSV written to: {CSV_OUT}")

if __name__ == "__main__":
    main()
