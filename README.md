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


Perfect — here's the finalized section **in pure Markdown**, ready to paste directly into your `README.md` file:

---

## 🔍 Geometric Hashing Performance Summary

**Setup:**

* **Points per image:** 70
* **Modes Evaluated:**

  1. **Small hash per model**, merged into a global `master_hash`
  2. **Direct build** into a single `master_hash` (no merge)

**Hash Map Backends:**

* `std::unordered_map`
* `boost::unordered_flat_map`

**Hardware:** AVX2-capable CPU

---

### 🔹 Mode 1: Build Small Hash per Model → Merge

| Version                                      | Cycles          | Speedup vs `std::unordered_map` | Speedup vs `boost::unordered_flat_map` |
| -------------------------------------------- | --------------- | ------------------------------- | -------------------------------------- |
| 1. Baseline with `std::unordered_map`        | 409,394,394,442 | 1.00× (baseline)                | 0.12×                                  |
| 2. Baseline with `boost::unordered_flat_map` | 51,690,025,282  | **7.92×**                       | 1.00× (baseline)                       |
| 3. Optimization 1                            | 48,163,231,962  | **8.50×**                       | **1.07×**                              |
| 4. Optimization 2                            | 49,516,482,108  | **8.26×**                       | **1.04×**                              |
| 5. Optimization 3 (AVX2)                     | 42,740,376,208  | **9.58×**                       | **1.21×**                              |

---

### 🔹 Mode 2: Direct Global Master Hash Build

| Version                                      | Cycles          | Speedup vs `std::unordered_map` | Speedup vs `boost::unordered_flat_map` |
| -------------------------------------------- | --------------- | ------------------------------- | -------------------------------------- |
| 1. Baseline with `std::unordered_map`        | 877,776,409,726 | 1.00× (baseline)                | 0.10×                                  |
| 2. Baseline with `boost::unordered_flat_map` | 35,995,425,224  | **24.39×**                      | 1.00× (baseline)                       |
| 3. Optimization 1                            | 34,306,702,850  | **25.59×**                      | **1.05×**                              |
| 4. Optimization 2                            | 34,903,863,524  | **25.15×**                      | **1.03×**                              |
| 5. Optimization 3 (AVX2)                     | 31,412,902,898  | **27.94×**                      | **1.15×**                              |

---

### 💡 Insights

* Replacing `std::unordered_map` with `boost::unordered_flat_map` yields **8× to 24×** improvement depending on the mode.


