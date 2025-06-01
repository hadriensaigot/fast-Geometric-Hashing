# Geometric Hashing for 2D object recognition

## Project Goal

- Optimizes both preprocessing (hash table creation) and matching phases  
- Robust to translation, rotation, and scale transformations  
- Uses real or synthetic datasets with keypoint-based feature extraction (e.g., SIFT)  
- Focuses on algorithm performance and correctness, not feature extraction  
- Includes support for multiple object models and voting-based matching

## Files 

| File | Description |
|------|-------------|
| `base_imp_unordered_map.cpp` | Core geometric hashing implementation with two distinct modes: offline (hash table creation and storage) and online (hash table loading and object recognition) |
| `base_imp_unordered_map_full_run.cpp` | Integrated implementation that combines both offline and online phases in a single continuous run |
| `data_helper/image_loading.py` | Script to extract and filter images from COCO dataset |
| `data_helper/clean_annotations.py` | Removes entries with missing image files from annotations |
| `data_helper/resample_segmentation.py` | Resamples segmentation points to ensure consistent point count |
| `data_helper/visualize_segmentation.py` | Visualizes segmentation masks and extracted points |
| `data_helper/create_artificial_data.py` | Creates synthetic data for testing |

## Dataset Overview

This project uses a subset of the COCO2017 training dataset, focusing on three specific object categories:

- Airplanes
- Giraffes 
- Elephants

The data was extracted from the full COCO2017 train dataset and its corresponding annotations. The extraction process involves several filtering steps:

1. **Category Selection**: Only images containing instances of airplanes, giraffes, and elephants are selected.

2. **Quality Filters**: We apply a series of quality filters to ensure that only suitable objects and images are included in the dataset.

3. **Segmentation Data**: For each selected object, we extract:
   - Bounding box coordinates
   - Segmentation mask points
   - Category information
   - Image dimensions
  
4. **Visualization**: 
   - Original image display with overlaid segmentation points
   - Points are shown as blue circles connected by lines
   - Grid overlay with coordinate system for position reference

The final annotations for the geometric hashing process are created using only the segmentation mask coordinates. If these coordinates do not contain enough points, additional points are added to ensure a consistent number of points per object (200 points).


## Create Hash and Predict Object

The geometric hashing process consists of two main phases:

### 1. Offline Phase (Hash Table Creation)
- **Point Selection**: For each object in the training set:
  - Extract segmentation mask points from COCO annotations
  - Sample up to K points evenly distributed along the segmentation boundary
  - Each point is represented by its (x,y) coordinates

- **Hash Table Construction**:
  - For each object, create a geometric hash table that is invariant to:
    - Translation
    - Rotation
    - Scaling
  - The process involves:
    1. Taking pairs of points as basis points
    2. Transforming all other points relative to this basis
    3. Quantizing the transformed coordinates into bins
    4. Storing the model ID and basis point indices in the hash table

### 2. Online Phase (Object Recognition)
- **Test Image Processing**:
  - Extract up to 100 points from the test image's segmentation mask
  - Apply transformations to simulate different poses:
    - Translation (default: 30 units right, 20 units down)
    - Rotation (default: 15 degrees)
    - Scaling (default: 0.5x)

- **Matching Process**:
  1. For each pair of points in the test image:
     - Transform other points relative to this basis
     - Look up the transformed coordinates in the hash table
     - Accumulate votes for potential matches
  2. The object with the most votes is selected as the match
  3. Results include:
     - Winning model ID
     - Category name
     - Number of votes received

The system uses a bin size of 0.0001 for coordinate quantization, which can be adjusted to balance between precision and robustness to noise.

## Helper Functions

### Visualization
The visualization function (`visualize_model`) provides a clear view of the geometric hashing process:

- **Point Display**: Shows each point as a filled blue circle (radius: 4 pixels) with connecting lines (thickness: 2 pixels)
- **Coordinate System**: Displays a 50x50 pixel grid with labeled axes for easy position reference
- **Shape Representation**: Connects all points in sequence and closes the shape by connecting the last point to the first
- **Transformation Effects**: Visualizes how points move after applying translation, rotation, and scaling operations

## Run file test.cpp

- Compile code
g++ -std=c++17 -O3 test.cpp -o test -I/usr/local/include/opencv4 -L/usr/local/lib -lopencv_core -lopencv_imgcodecs -lopencv_features2d -lopencv_imgproc -lopencv_highgui -lopencv_flann -lopencv_xfeatures2d

g++ -std=c++17 test_artificial.cpp -o test -I/usr/local/include/opencv4 -L/usr/local/lib -lopencv_core -lopencv_imgcodecs -lopencv_features2d -lopencv_imgproc -lopencv_highgui -lopencv_flann -lopencv_xfeatures2d -lboost_serialization


- Train hashes
./test offline 

- Test on new image
./test online
