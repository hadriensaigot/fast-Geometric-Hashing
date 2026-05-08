---
title: Fast Geometric Hashing for 2D object recognition
author: Hadrien Saigot, Mohamed Sheikh Mohamud Ahmed, Maximilian Fricke, Ferdinand Nussbaum
---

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
| `main.cpp` | The primary implementation file that houses the core geometric hashing algorithm. It includes the **warm-up** phase and various **optimizations**, facilitating a seamless continuous run that encompasses both hash table construction and prediction. |
| `base_imp_unordered_map.cpp` | Base geometric hashing implementation with two distinct modes: offline (hash table creation and storage) and online (hash table loading and object recognition) |
| `base_imp_unordered_map_full_run.cpp` | Base implementation that combines both offline and online phases in a single continuous run |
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
  - Extract up to N points from the test image's segmentation mask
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
The `visualize_model` function illustrates geometric hashing by showing original or transformed points as blue circles, a 50x50 grid for reference, and connecting points to form shapes.

## Optimizations

### Build Hash

The geometric hashing implementation includes 4 levels of optimizations for the hash table building process:

#### Level 0 (Base Implementation)
- Basic implementation without optimizations
- Uses standard point transformations and hash table operations
- Serves as the baseline for performance comparison

#### Level 1 (Strength Reduction)
- Precomputes loop-invariant terms
- Avoids unnecessary point copies
- Uses precomputed inverse bin size for faster quantization
- Reduces function call overhead by inlining transformations

#### Level 2 (Cache Optimization)
- Implements Structure of Arrays (SoA) for better cache locality
- Uses prefetching for upcoming point data
- Pre-allocates memory for points to improve cache utilization
- Maintains the same algorithmic approach with better memory access patterns

#### Level 3 (Memory and Computation Optimization)
- Pre-allocates memory for common basis pairs
- Processes points in batches for better cache utilization
- Implements manual strength reduction and common subexpression elimination
- Uses prefetching with larger lookahead (4 points ahead)
- Preallocates typical vector sizes to reduce reallocations

#### Level 4 (SIMD Vectorization)
- Uses AVX2 intrinsics for SIMD operations
- Aligns memory for better vectorization
- Processes 4 points simultaneously using 256-bit vector operations
- Implements vectorized transformations and quantizations
- Handles remainder points separately for non-aligned data
- Uses aligned memory allocation with `_mm_malloc`

Each optimization level builds upon the previous one, with Level 4 providing the highest performance through SIMD vectorization while maintaining the same algorithmic correctness.

## Compile and run

### For complete run (including final implementation main)

Compile

g++ -std=c++17 -O2 -march=native -DOPT_LEVEL=4 $(pkg-config --cflags opencv4) main.cpp $(pkg-config --libs opencv4) -lboost_serialization -o test

Different Optimization level

-DOPT_LEVEL=0 \
-DOPT_LEVEL=1 \
-DOPT_LEVEL=2 \
-DOPT_LEVEL=3 \
-DOPT_LEVEL=4 \

Complete run

./test

### For files with seperate offline and online phase

Compile

g++ -std=c++17 -O2 -march=native -DOPT_LEVEL=4 $(pkg-config --cflags opencv4) main.cpp $(pkg-config --libs opencv4) -lboost_serialization -o test

Different Optimization level

-DOPT_LEVEL=0 \
-DOPT_LEVEL=1 \
-DOPT_LEVEL=2 \
-DOPT_LEVEL=3 \
-DOPT_LEVEL=4 \


Offline / Online phase

Train hashes
./test offline

Test on new image
./test online
