import os
import json
import numpy as np

# === CONFIGURATION ===
input_json_path = "data_artificical/200_annotations.json"
output_json_path = "data_artificical/1000_resampled_annotations.json"
MAX_POINTS = 1000  # Desired number of segmentation points

# === Helper Function ===
def resample_polygon(polygon, num_points):
    coords = np.array(polygon).reshape(-1, 2)
    if not np.array_equal(coords[0], coords[-1]):
        coords = np.vstack([coords, coords[0]])

    dists = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    cumulative = np.insert(np.cumsum(dists), 0, 0)
    total_length = cumulative[-1]

    if total_length == 0 or len(coords) < 2:
        # Not enough length to interpolate; just repeat first point
        return [coord for pt in coords[:1].repeat(num_points, axis=0) for coord in pt]

    new_lengths = np.linspace(0, total_length, num_points + 1)[:-1]
    resampled = []

    for l in new_lengths:
        idx = np.searchsorted(cumulative, l) - 1
        idx = max(0, min(idx, len(coords) - 2))

        t = (l - cumulative[idx]) / (cumulative[idx + 1] - cumulative[idx] + 1e-8)
        pt = (1 - t) * coords[idx] + t * coords[idx + 1]
        resampled.append(pt.tolist())

    return [coord for pt in resampled for coord in pt]  # flatten to x1,y1,...

# === Load and Process Annotations ===
with open(input_json_path, 'r') as f:
    data = json.load(f)

resampled_data = {}

for img_name, objects in data.items():
    new_objects = []
    for obj in objects:
        seg = obj.get("segmentation", [])
        if not seg or not seg[0]:
            continue
        original_poly = seg[0]
        num_current_points = len(original_poly) // 2

        if num_current_points < MAX_POINTS:
            new_seg = resample_polygon(original_poly, MAX_POINTS)
            obj["segmentation"] = [new_seg]
        new_objects.append(obj)
    resampled_data[img_name] = new_objects

# === Save New File ===
with open(output_json_path, 'w') as f:
    json.dump(resampled_data, f, indent=2)

print(f"✅ Resampled annotations saved to: {output_json_path}")
