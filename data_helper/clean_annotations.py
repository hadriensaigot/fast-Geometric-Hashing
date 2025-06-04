import os
import json


"""
This script removes entries with missing image files from the annotations.

It reads a JSON annotation file containing image annotations and removes any entries
where the corresponding image file does not exist on disk.

"""
# Paths
base_dir = "data_artificical/"
image_dir = os.path.join(base_dir, "images")
annot_path = os.path.join(base_dir, "200_resampled_annotations.json")
cleaned_annot_path = os.path.join(base_dir, "200_resampled_cleaned_annotations.json")  # Output file

# Load annotations
with open(annot_path, "r") as f:
    annotations = json.load(f)

# Remove entries with missing image files
cleaned_annotations = {}
removed_count = 0

for image_name, annots in annotations.items():
    image_path = os.path.join(image_dir, image_name)
    if os.path.exists(image_path):
        cleaned_annotations[image_name] = annots
    else:
        removed_count += 1
        print(f"Removed: {image_name} (image not found)")

# Save cleaned annotations
with open(cleaned_annot_path, "w") as f:
    json.dump(cleaned_annotations, f, indent=2)

print(f"\nDone. Removed {removed_count} entries. "
      f"Saved cleaned annotations to: {cleaned_annot_path}")
