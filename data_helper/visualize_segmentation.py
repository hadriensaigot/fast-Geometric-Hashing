import os
import json
import cv2
import matplotlib.pyplot as plt

'''
Run the script.
Press → or n for next image.
Press ← or p for previous image.
Viewer will exit automatically when all unseen images have been shown.
'''
# === Configuration ===
image_folder = "data_artificical/images"
annotation_file = "data_artificical/200_annotations.json"

# === Load annotations ===
with open(annotation_file, 'r') as f:
    annotations = json.load(f)

image_list = list(annotations.keys())
current_idx = 0
shown_indices = set()  # Track which images have been shown

fig, axs = plt.subplots(1, 2, figsize=(12, 6))  # Create once

def show_image(idx):
    current_image = image_list[idx]
    ann_data = annotations[current_image][0]
    segmentation = ann_data["segmentation"]
    width = ann_data["width"]
    height = ann_data["height"]
    image_path = os.path.join(image_folder, current_image)

    img = cv2.imread(image_path)
    if img is None:
        print(f"Image not found: {image_path}, skipping...")
        return False

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    poly = segmentation[0]
    x_coords = poly[::2]
    y_coords = poly[1::2]

    axs[0].clear()
    axs[0].imshow(img_rgb)
    axs[0].plot(x_coords + [x_coords[0]], y_coords + [y_coords[0]], 'r-', linewidth=2)
    #axs[0].set_title(f"Segmentation on Image: {current_image}")
    axs[0].axis("off")

    axs[1].clear()
    axs[1].set_aspect('equal')
    axs[1].set_xlim(0, width)
    axs[1].set_ylim(height, 0)
    axs[1].plot(x_coords + [x_coords[0]], y_coords + [y_coords[0]], 'b-o')
    #axs[1].set_title("Segmentation in Coordinate System")
    axs[1].set_xlabel("X")
    axs[1].set_ylabel("Y")
    axs[1].grid(True)

    fig.tight_layout()
    fig.canvas.draw()
    return True

def on_key(event):
    global current_idx, shown_indices

    if event.key in ['right', 'n']:
        direction = 1
    elif event.key in ['left', 'p']:
        direction = -1
    else:
        return

    total = len(image_list)
    steps = 0

    while 0 <= current_idx + direction < total and steps < total:
        current_idx += direction
        steps += 1
        if current_idx in shown_indices:
            continue
        if show_image(current_idx):
            shown_indices.add(current_idx)
            return

    print("Reached the end. No more unseen valid images.")
    plt.close()

# === Start Visualization ===
if show_image(current_idx):
    shown_indices.add(current_idx)
    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()
else:
    print("First image failed to load.")
