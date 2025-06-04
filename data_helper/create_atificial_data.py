import os
import json

# ========== CONFIGURATION ==========
input_annotations_path = "data_images/annotations.json"  # Your full JSON file
images_dir = "data_images/images"                        # Folder containing images you want to keep
output_annotations_path = "data_artificical/artificial_annotations.json"  # Output path

# ========== LOAD ANNOTATIONS ==========
with open(input_annotations_path, 'r') as f:
    all_annotations = json.load(f)

# ========== GET EXISTING IMAGES ==========
existing_images = set(os.listdir(images_dir))
print(f"Found {len(existing_images)} images in folder.")

# ========== FILTER ANNOTATIONS ==========
filtered_annotations = {}

for file_name, data in all_annotations.items():
    if file_name in existing_images:
        filtered_annotations[file_name] = data

print(f"Filtered down to {len(filtered_annotations)} image annotations.")

# ========== SAVE ==========
with open(output_annotations_path, 'w') as f:
    json.dump(filtered_annotations, f, indent=2)

print(f"Saved filtered annotations to {output_annotations_path}")
