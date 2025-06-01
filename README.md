# Geometric Hashing for 2D object recognition

## Project Goal

- Optimizes both preprocessing (hash table creation) and matching phases  
- Robust to translation, rotation, and scale transformations  
- Uses real or synthetic datasets with keypoint-based feature extraction (e.g., SIFT)  
- Focuses on algorithm performance and correctness, not feature extraction  
- Includes support for multiple object models and voting-based matching

## Dataset Overview

This project uses a subset of the COCO2017 training dataset, focusing on three specific object categories:

- Airplanes
- Giraffes 
- Elephants

The data was extracted from the full COCO2017 train dataset and its corresponding annotations. Only images containing instances of these three object categories were selected.


## Compile and run

### test_artificial_hash:

1. Compile

g++ -std=c++17 -O2 -mavx test_artificial_hash.cpp \
  -DOPT_LEVEL=3 \
  -I/usr/local/include/opencv4 -L/usr/local/lib \
  -lopencv_core -lopencv_imgproc -lopencv_highgui -lopencv_features2d \
  -lboost_serialization \
  -o test

2. Different Optimization level

-DOPT_LEVEL=0 \    
-DOPT_LEVEL=1 \   
-DOPT_LEVEL=2 \  
-DOPT_LEVEL=3 \    
  

3. Offline / Online phase
- Train hashes
./test offline 

- Test on new image
./test online



## Optimizations

### **Original (`build_TRS_hash`)**

* Baseline implementation without optimizations.
* Uses nested loops to build a hash table of transformed coordinates.
* Calls a separate `transform` function for each point.
* No reuse of calculations; redundancies exist.

---

### **Optimization 1 (`build_TRS_hash_opt1`)**

* **Strength reduction:** Uses multiplication with `inv_bin_size` instead of division by `bin_size`.
* **Function inlining:** Inlines the `transform` logic to reduce function call overhead.
* **Loop-invariant code hoisting:** Precomputes constants like `cosA`, `sinA`, `scale_factor` outside inner loop.
* **Avoids unnecessary copying:** Uses references for `point` structs.

---

### **Optimization 2 (`build_TRS_hash_opt2`)**

* **Structure of Arrays (SoA):** Splits coordinates into separate `x_coords` and `y_coords` arrays for better cache locality.
* **Memory prefetching:** Uses `__builtin_prefetch` to load upcoming data into cache early.
* **Hash table reserve:** Pre-allocates space for the hash table to reduce dynamic resizing.
* **Loop direction tuning:** Ensures better cache performance by ordering loops for forward access.

---

### **Optimization 3 (`build_TRS_hash_opt3`)**

* **SIMD parallelism (AVX2):** Uses AVX2 intrinsics (`__m256d`) to process 4 points simultaneously.
* **Vectorized math operations:** Performs subtraction, multiplication, and addition on vectors.
* **Partial vectorization:** Handles most points with AVX2, but falls back to scalar code for edge cases or misaligned points.
* **Manual unrolling:** Uses manual branching to skip vectorized computation if basis points overlap with current index.

---


### Results so far

points per image: 70

1. Baseline with unordered_map:                     Cycles 409394394442
2. Baseline with boost::unordered_flat_map:         Cycles  51690025282
3. Optimization 1 with boost::unordered_flat_map:   Cycles  48163231962
4. Optimization 2 with boost::unordered_flat_map:   Cycles  49516482108
5. Optimization 3 with boost::unordered_flat_map:   Cycles  42740376208


### Speedup 

| Version                                      | Cycles          | Speedup vs Old Baseline (`std::unordered_map`) |
| -------------------------------------------- | --------------- | ---------------------------------------------- |
| 1. Baseline with `std::unordered_map`        | 409,394,394,442 | 1.00× (baseline)                               |
| 2. Baseline with `boost::unordered_flat_map` | 51,690,025,282  | **7.92×**                                      |
| 3. Optimization 1                            | 48,163,231,962  | **8.50×**                                      |
| 4. Optimization 2                            | 49,516,482,108  | **8.26×**                                      |
| 5. Optimization 3 (AVX2)                     | 42,740,376,208  | **9.58×**                                      |



| Version                                      | Cycles         | Speedup vs New Baseline (`boost::unordered_flat_map`) |
| -------------------------------------------- | -------------- | ----------------------------------------------------- |
| 2. Baseline with `boost::unordered_flat_map` | 51,690,025,282 | 1.00× (new baseline)                                  |
| 3. Optimization 1                            | 48,163,231,962 | **1.07×**                                             |
| 4. Optimization 2                            | 49,516,482,108 | **1.04×**                                             |
| 5. Optimization 3 (AVX2)                     | 42,740,376,208 | **1.21×**                                             |
