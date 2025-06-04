import os
import json
from pycocotools.coco import COCO
import shutil

# ========== CONFIGURATION ==========
# COCO annotations and images folder
ANNOTATION_FILE = 'data_max/annotations-3/instances_train2017.json'  # path to COCO annotations
IMAGES_DIR = 'data_max/train2017'  # path to COCO images folder
OUTPUT_DIR = 'data_max/output'  # where to save images + boxes

# ========== FILTER SETTINGS ==========
ALLOWED_CATEGORIES = ['airplane', 'giraffe', 'elephant']
MAX_OBJECTS_PER_IMAGE = 1
MIN_BOX_AREA_RATIO = 0.1  # Box must cover at least 10% of image area
MAX_ASPECT_RATIO = 5.0    # Max allowed aspect ratio

# ========== MAKE OUTPUT FOLDERS ==========
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'images'), exist_ok=True)

# ========== LOAD COCO ==========
print("Loading COCO annotations...")
coco = COCO(ANNOTATION_FILE)

# Get category ids for allowed categories
allowed_cat_ids = []
for cat in coco.loadCats(coco.getCatIds()):
    if cat['name'] in ALLOWED_CATEGORIES:
        allowed_cat_ids.append(cat['id'])

print(f"Allowed category IDs: {allowed_cat_ids}")

# Get all image ids
image_ids = coco.getImgIds()

# Save boxes here
annotations_output = {}

# ========== PROCESS IMAGES ==========
print(f"Processing {len(image_ids)} images...")
for img_id in image_ids:
    img_info = coco.loadImgs(img_id)[0]
    file_name = img_info['file_name']
    image_path = os.path.join(IMAGES_DIR, file_name)

    # Make sure image exists
    if not os.path.exists(image_path):
        continue

    img_width = img_info['width']
    img_height = img_info['height']
    img_area = img_width * img_height

    # Get annotations (bounding boxes) for this image
    ann_ids = coco.getAnnIds(imgIds=img_id)
    anns = coco.loadAnns(ann_ids)

    boxes = []
    for ann in anns:
        if 'bbox' in ann:
            # FILTERS
            if ann.get('iscrowd', 0) == 1:
                continue
            if ann.get('area', 0) < 500:
                continue

            bbox = ann['bbox']  # [x, y, width, height]
            if bbox[2] < 10 or bbox[3] < 10:
                continue

            # Area relative to image size
            box_area = bbox[2] * bbox[3]
            box_area_ratio = box_area / img_area
            if box_area_ratio < MIN_BOX_AREA_RATIO:
                continue

            # Aspect ratio check
            aspect_ratio = max(bbox[2], bbox[3]) / min(bbox[2], bbox[3])
            if aspect_ratio > MAX_ASPECT_RATIO:
                continue

            # Only allowed categories
            if ann['category_id'] not in allowed_cat_ids:
                continue

            # Passed all checks, save
            boxes.append({
                "width": img_width,
                "height": img_height,
                "bbox": bbox,
                "segmentation": ann.get("segmentation", []),
                "id": ann["id"],
                "category_id": ann['category_id'],
                "category_name": coco.loadCats(ann['category_id'])[0]['name']
            })


    # After filtering, check how many valid boxes
    if len(boxes) == 0 or len(boxes) > MAX_OBJECTS_PER_IMAGE:
        continue  # Skip images with 0 or too many valid objects

    # Copy image to output folder
    #shutil.copy(image_path, os.path.join(OUTPUT_DIR, 'images', file_name))

    # Save annotations
    annotations_output[file_name] = boxes

# ========== SAVE BOXES ==========
with open(os.path.join(OUTPUT_DIR, 'annotations.json'), 'w') as f:
    json.dump(annotations_output, f, indent=2)

print(f"Finished! Images and annotations saved in {OUTPUT_DIR}")
