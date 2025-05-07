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

## Run file test.cpp

- Compile code
g++ -std=c++17 -O3 test.cpp -o test -I/usr/local/include/opencv4 -L/usr/local/lib -lopencv_core -lopencv_imgcodecs -lopencv_features2d -lopencv_imgproc -lopencv_highgui -lopencv_flann -lopencv_xfeatures2d

g++ -std=c++17 test_artificial.cpp -o test -I/usr/local/include/opencv4 -L/usr/local/lib -lopencv_core -lopencv_imgcodecs -lopencv_features2d -lopencv_imgproc -lopencv_highgui -lopencv_flann -lopencv_xfeatures2d -lboost_serialization


- Train hashes
./test offline 

- Test on new image
./test online
