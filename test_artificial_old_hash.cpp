// Required includes for data structures, OpenCV functionality, and file handling
#include <unordered_map>
#include <map>
#include <vector>
#include <cmath>
#include <complex.h>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <fstream>
#include <iostream>
#include <string>
#include <algorithm>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <boost/archive/text_iarchive.hpp>
#include <boost/serialization/map.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/unordered_map.hpp>
#include <boost/serialization/serialization.hpp>
#include <memory>
#include "tsc_x86.h"
#include <immintrin.h>  // AVX2 intrinsics

using json = nlohmann::json;
namespace fs = std::filesystem;

// ================================
// Structs 
// ================================

// Basic 2D point structure
typedef struct {
    double x;        
    double y;        
} point;

// Structure to represent a model with its points and metadata
typedef struct {
    int model_id;    // Unique identifier for the object
    point* points;   // Array of feature points
    int len;         // Number of points
} model;

// Structure for transformed coordinates and bin size
typedef struct {
    double rx;
    double ry;
    double bin_size;

    template <class Archive>
    void serialize(Archive &ar, const unsigned int version) {
        ar &rx;
        ar &ry;
        ar &bin_size;
    }
} bin_pair;

// Structure for point pair indices
typedef struct {
    int i;
    int j;

    template <class Archive>
    void serialize(Archive &ar, const unsigned int version) {
        ar &i;
        ar &j;
    }
} indices;

// Structure for hash table row entry
typedef struct {
    int model_id;
    indices basis;

    template <class Archive>
    void serialize(Archive &ar, const unsigned int version) {
        ar &model_id;
        ar &basis;
    }
} hrow;

// Structure for vote counting
typedef struct {
    hrow row;
    indices ij;
} vote_index;

// ================================
// Data structures
// ================================

// Main data structures for geometric hashing
typedef std::unordered_map<bin_pair, std::vector<hrow*>> hash_table;  // Hash table mapping transformed coords to model points
//typedef robin_hood::unordered_flat_map<bin_pair, std::vector<hrow*>> hash_table;  // Hash table mapping transformed coords to model points
typedef std::map<vote_index, int> votes;  // Vote counter for matching




// ================================
// Point-level Transformations
// ================================

point translate_point(const point& p, double tx, double ty) {
    return {p.x + tx, p.y + ty};
}

point scale_point_relative(const point& p, const point& basis1, const point& basis2, double scale) {
    // Midpoint of basis
    double mx = 0.5 * (basis1.x + basis2.x);
    double my = 0.5 * (basis1.y + basis2.y);

    // Translate to local coordinate system
    double tx = p.x - mx;
    double ty = p.y - my;

    // Scale relative to midpoint
    double sx = tx * scale;
    double sy = ty * scale;

    // Translate back to global coords
    return {sx + mx, sy + my};
}


point rotate_point(const point& p, double angle_rad) {
    return {p.x * cos(angle_rad) - p.y * sin(angle_rad), p.x * sin(angle_rad) + p.y * cos(angle_rad)};
}

point rotate_around(const point& p, const point& center, double angle_rad) {
    point shifted = {p.x - center.x, p.y - center.y};
    point rotated = rotate_point(shifted, angle_rad);
    return {rotated.x + center.x, rotated.y + center.y};
}

// ---------------------------
// Model-level Transformation
// ---------------------------

void transform_model(model& m, double tx = 0.0, double ty = 0.0,double center_x = 0.0, double center_y = 0.0, double angle_rad = 0.0, double scaling = 1.0) {
    point basis1 = {m.points[0].x, m.points[0].y};
    point basis2 = {m.points[1].x, m.points[1].y};
    for (int i = 0; i < m.len; ++i) {
        point p = m.points[i];

        // Translate
        if (tx != 0.0 || ty != 0.0) p = translate_point(p, tx, ty);

        // Rotate
        if (angle_rad != 0.0) p = rotate_around(p, {center_x, center_y}, angle_rad);

        // Scale relative to basis points
        if (scaling != 1.0 ) {
            // Use first two points as basis if available
            if (m.len >= 2) {
                p = scale_point_relative(p, basis1, basis2, scaling); // Assuming uniform scaling for now
            }
        }

        m.points[i] = p;
    }
}




// ================================
// Comparison operators
// ================================

// Comparison operators needed for data structures
bool operator<(const vote_index& a, const vote_index& b) {
    if (a.row.model_id != b.row.model_id) return a.row.model_id < b.row.model_id;
    if (a.row.basis.i != b.row.basis.i) return a.row.basis.i < b.row.basis.i;
    if (a.row.basis.j != b.row.basis.j) return a.row.basis.j < b.row.basis.j;
    if (a.ij.i != b.ij.i) return a.ij.i < b.ij.i;
    return a.ij.j < b.ij.j;
}

// Equality operator for bin pairs (used in hash table)
bool operator==(const bin_pair& a, const bin_pair& b) {
    return (int)a.rx == (int)b.rx && (int)a.ry == (int)b.ry;
}

// ================================
// Hash function
// ================================

// Custom hash function for bin_pair to enable use in unordered_map
namespace std {
    template<> struct hash<bin_pair> {
        size_t operator()(const bin_pair& bp) const {
            return hash<int>()((int)bp.rx) ^ (hash<int>()((int)bp.ry) << 1);
        }
    };
}



// ================================
// Visualize model
// ================================
void visualize_model(const model& m, int width, int height, const std::string& window_name = "Coordinate Segmentation") {
    // Create blank white image
    cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(255, 255, 255));

    // Drawing settings
    cv::Scalar blue(255, 0, 0);
    cv::Scalar grey(200, 200, 200);
    cv::Scalar black(0, 0, 0);
    int radius = 4;
    int thickness = 2;
    int grid_step = 50;

    // Draw vertical grid lines every 50 pixels
    for (int x = 0; x <= width; x += grid_step) {
        cv::line(canvas, cv::Point(x, 0), cv::Point(x, height), grey, 1);
        cv::putText(canvas, std::to_string(x), cv::Point(x + 2, 12), cv::FONT_HERSHEY_PLAIN, 0.8, black, 1);
    }

    // Draw horizontal grid lines every 50 pixels
    for (int y = 0; y <= height; y += grid_step) {
        cv::line(canvas, cv::Point(0, y), cv::Point(width, y), grey, 1);
        cv::putText(canvas, std::to_string(y), cv::Point(2, y - 2), cv::FONT_HERSHEY_PLAIN, 0.8, black, 1);
    }

    // Draw black frame
    cv::rectangle(canvas, cv::Point(0, 0), cv::Point(width - 1, height - 1), black, 2);

    // Draw points and lines
    for (int i = 0; i < m.len; ++i) {
        point pt = m.points[i];
        cv::Point cv_pt((int)pt.x, (int)pt.y);
        cv::circle(canvas, cv_pt, radius, blue, cv::FILLED);

        if (i > 0) {
            point prev = m.points[i - 1];
            cv::line(canvas, cv::Point((int)prev.x, (int)prev.y), cv_pt, blue, thickness);
        }
    }

    // Optionally close the shape
    if (m.len > 1) {
        point first = m.points[0];
        point last = m.points[m.len - 1];
        cv::line(canvas, cv::Point((int)last.x, (int)last.y), cv::Point((int)first.x, (int)first.y), blue, thickness);
    }

    // Display the result
    cv::imshow(window_name, canvas);
    cv::waitKey(0);
}


// get_max_points should give back like similar distributed points aloing the segmentation points, so when we only want 20 points and have 200 it should tzake every 10th
// Takes a model and returns a model with max_points evenly distributed points
model get_max_points(const model& m, int max_points) {
    model result;
    result.model_id = m.model_id;
    result.len = max_points;
    result.points = new point[max_points];

    // If we already have fewer points than max_points, just copy them
    if (m.len <= max_points) {
        result.len = m.len;
        for (int i = 0; i < m.len; i++) {
            result.points[i] = m.points[i];
        }
        return result;
    }

    // Calculate stride to get evenly distributed points
    double stride = (double)m.len / max_points;

    // Sample points at regular intervals
    for (int i = 0; i < max_points; i++) {
        int idx = (int)(i * stride);
        // Ensure we don't go out of bounds
        if (idx >= m.len) idx = m.len - 1;
        result.points[i] = m.points[idx];
    }


    return result;
}



// ================================
// Transform point coordinates relative to basis points
// ================================

// This creates pose-invariant coordinates for geometric hashing
bin_pair transform(point p1, point p2, point p) {
    // double dx = p2.x - p1.x, dy = p2.y - p1.y;
    // double len = hypot(dx, dy);
    // if (len < 1e-12) return {0, 0, -1.0};  // Invalid basis
    // // Create unit vector for new coordinate system
    // double ux = dx / len, uy = dy / len;
    // // Transform point relative to basis
    // double px = p.x - p1.x, py = p.y - p1.y;
    // double rx = (px * ux + py * uy);        // x coordinate in new system
    // double ry = (-px * uy + py * ux);       // y coordinate in new system

    double mx = 0.5 * (p1.x + p2.x);
    double my = 0.5 * (p1.y + p2.y);
    double tx = p.x - mx;
    double ty = p.y - my;
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double len = std::hypot(dx, dy);
    if (len < 1e-12) return {0, 0, -1.0};  // Invalid basis

    double angle = std::atan2(dy, dx);
    double cosA = std::cos(-angle);
    double sinA = std::sin(-angle);

    double rx = tx * cosA - ty * sinA;
    double ry = tx * sinA + ty * cosA;
    double sf = 2.0 / len;
    rx *= sf;
    ry *= sf;

    return {rx, ry, len};
}

// ================================
// Build geometric hash table
// ================================

// This creates a pose-invariant representation for matching
hash_table build_TRS_hash(model& m, double bin_size) {
    hash_table htable;
    // For each possible basis pair of points
    for (int i = 0; i < m.len; ++i) {
        for (int j = i + 1; j < m.len; ++j) {
            point p1 = m.points[i], p2 = m.points[j];
            // Transform all other points relative to this basis
            for (int k = 0; k < m.len; ++k) {
                if (k == i || k == j) continue;
                bin_pair binned = transform(p1, p2, m.points[k]);
                if (binned.bin_size < 0) continue;
                // Quantize coordinates and store in hash table
                int uq = round(binned.rx / bin_size), vq = round(binned.ry / bin_size);
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};
                hrow* entry = new hrow{m.model_id, {i, j}};
                htable[quantized_bin].push_back(entry);
            }
        }
    }
    return htable; 
}


// Strength reduction:	                Division rx / bin_size → multiplication rx * inv_bin_size
// Loop-invariant precomputation:	    angle, cos, sin, mid_x, scale only once per (i, j)
// Function inlining:	                Removed transform() call entirely — now inline
// Better structure:	                Variables declared in tighter scopes (e.g., inside for)
// Compiler help:	                    Simple, flat loops easier to vectorize and analyze

hash_table build_TRS_hash_optimized_1(model& m, double bin_size) {
    hash_table htable;
    const double inv_bin_size = 1.0 / bin_size;  // Strength reduction

    for (int i = 0; i < m.len; ++i) {
        for (int j = i + 1; j < m.len; ++j) {
            const point& p1 = m.points[i];  // Avoid copy
            const point& p2 = m.points[j];

            // Precompute loop-invariant terms
            const double dx = p2.x - p1.x;
            const double dy = p2.y - p1.y;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;  // Early exit for invalid basis

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1.x + p2.x);
            const double my = 0.5 * (p1.y + p2.y);
            const double scale_factor = 2.0 / len;  // Precompute

            for (int k = 0; k < m.len; ++k) {
                if (k == i || k == j) continue;

                const point& p = m.points[k];  // Avoid copy
                const double tx = p.x - mx;
                const double ty = p.y - my;

                // Inlined transform (no function call overhead)
                double rx = tx * cosA - ty * sinA;
                double ry = tx * sinA + ty * cosA;
                rx *= scale_factor;
                ry *= scale_factor;

                // Quantization using precomputed inv_bin_size
                const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                hrow* entry = new hrow{m.model_id, {i, j}};
                htable[quantized_bin].push_back(entry);
            }
        }
    }
    return htable;
}

// In Optimized 2,
hash_table build_TRS_hash_optimized_2(model& m, double bin_size, std::vector<hrow>& hrow_pool) {
    hash_table htable;
    const double inv_bin_size = 1.0 / bin_size;

    for (int i = 0; i < m.len; ++i) {
        for (int j = i + 1; j < m.len; ++j) {
            const point& p1 = m.points[i];
            const point& p2 = m.points[j];

            const double dx = p2.x - p1.x;
            const double dy = p2.y - p1.y;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1.x + p2.x);
            const double my = 0.5 * (p1.y + p2.y);
            const double scale_factor = 2.0 / len;

            for (int k = 0; k < m.len; ++k) {
                if (k == i || k == j) continue;

                const point& p = m.points[k];
                const double tx = p.x - mx;
                const double ty = p.y - my;

                double rx = tx * cosA - ty * sinA;
                double ry = tx * sinA + ty * cosA;
                rx *= scale_factor;
                ry *= scale_factor;

                const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                hrow_pool.push_back({m.model_id, {i, j}});
                htable[quantized_bin].push_back(&hrow_pool.back());
            }
        }
    }
    return htable;
}

hash_table build_TRS_hash_optimized_3(model& m, double bin_size, std::vector<hrow>& hrow_pool) {
    hash_table htable;
    const double inv_bin_size = 1.0 / bin_size;
    hrow_pool.reserve(m.len * m.len);

    // Pre-cache points in contiguous memory
    std::vector<point> points_cache(m.points, m.points + m.len);

    for (int i = 0; i < m.len; ++i) {
        const point& p1 = points_cache[i];
        
        for (int j = i + 1; j < m.len; ++j) {
            const point& p2 = points_cache[j];
            
            // Precompute basis terms
            const double dx = p2.x - p1.x;
            const double dy = p2.y - p1.y;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1.x + p2.x);
            const double my = 0.5 * (p1.y + p2.y);
            const double scale_factor = 2.0 / len;

            // Process in chunks for better cache utilization
            constexpr int CHUNK_SIZE = 64; // ~1 cache line worth of points
            for (int k_start = 0; k_start < m.len; k_start += CHUNK_SIZE) {
                int k_end = std::min(k_start + CHUNK_SIZE, m.len);
                
                for (int k = k_start; k < k_end; ++k) {
                    if (k == i || k == j) continue;

                    const point& p = points_cache[k];
                    const double tx = p.x - mx;
                    const double ty = p.y - my;

                    double rx = tx * cosA - ty * sinA;
                    double ry = tx * sinA + ty * cosA;
                    rx *= scale_factor;
                    ry *= scale_factor;

                    const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                    const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                    bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                    hrow_pool.push_back({m.model_id, {i, j}});
                    htable[quantized_bin].push_back(&hrow_pool.back());
                }
            }
        }
    }
    return htable;
}



// // Optimization 4
hash_table build_TRS_hash_optimized_4(model& m, double bin_size, std::vector<hrow>& hrow_pool) {
    hash_table htable;
    const double inv_bin_size = 1.0 / bin_size;
    hrow_pool.reserve(m.len * m.len);

    // Prepare aligned x and y arrays
    std::vector<double> x(m.len);
    std::vector<double> y(m.len);
    for (int i = 0; i < m.len; ++i) {
        x[i] = m.points[i].x;
        y[i] = m.points[i].y;
    }

    for (int i = 0; i < m.len; ++i) {
        for (int j = i + 1; j < m.len; ++j) {
            const double x1 = x[i], y1 = y[i];
            const double x2 = x[j], y2 = y[j];
            const double dx = x2 - x1;
            const double dy = y2 - y1;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (x1 + x2);
            const double my = 0.5 * (y1 + y2);
            const double scale_factor = 2.0 / len;

            // Broadcast scalars
            __m256d v_mx = _mm256_set1_pd(mx);
            __m256d v_my = _mm256_set1_pd(my);
            __m256d v_cosA = _mm256_set1_pd(cosA);
            __m256d v_sinA = _mm256_set1_pd(sinA);
            __m256d v_scale = _mm256_set1_pd(scale_factor);
            __m256d v_inv_bin = _mm256_set1_pd(inv_bin_size);

            int k = 0;
            for (; k <= m.len - 4; k += 4) {
                // Skip any lanes that are i or j (masking in scalar post-processing)
                __m256d v_x = _mm256_loadu_pd(&x[k]);
                __m256d v_y = _mm256_loadu_pd(&y[k]);

                __m256d v_tx = _mm256_sub_pd(v_x, v_mx);
                __m256d v_ty = _mm256_sub_pd(v_y, v_my);

                __m256d v_rx = _mm256_mul_pd(_mm256_sub_pd(
                    _mm256_mul_pd(v_tx, v_cosA), _mm256_mul_pd(v_ty, v_sinA)), v_scale);
                __m256d v_ry = _mm256_mul_pd(_mm256_add_pd(
                    _mm256_mul_pd(v_tx, v_sinA), _mm256_mul_pd(v_ty, v_cosA)), v_scale);

                __m256d v_uq = _mm256_round_pd(_mm256_mul_pd(v_rx, v_inv_bin), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256d v_vq = _mm256_round_pd(_mm256_mul_pd(v_ry, v_inv_bin), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

                alignas(32) double uq[4], vq[4];
                _mm256_store_pd(uq, v_uq);
                _mm256_store_pd(vq, v_vq);

                for (int lane = 0; lane < 4; ++lane) {
                    int k_index = k + lane;
                    if (k_index == i || k_index == j || k_index >= m.len) continue;
                    bin_pair bin = {uq[lane], vq[lane], bin_size};
                    hrow_pool.push_back({m.model_id, {i, j}});
                    htable[bin].push_back(&hrow_pool.back());
                }
            }

            // Scalar fallback for leftovers
            for (; k < m.len; ++k) {
                if (k == i || k == j) continue;
                const double tx = x[k] - mx;
                const double ty = y[k] - my;

                double rx = (tx * cosA - ty * sinA) * scale_factor;
                double ry = (tx * sinA + ty * cosA) * scale_factor;

                const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                hrow_pool.push_back({m.model_id, {i, j}});
                htable[quantized_bin].push_back(&hrow_pool.back());
            }
        }
    }

    return htable;
}



// ================================
// Match scene points against hash table
// ================================

// Returns votes for potential matches
votes match_scene_TRS(point* scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    // Similar to build_TRS_hash, but looks up in hash table instead of storing
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            for (int k = 0; k < m; ++k) {
                if (k == i || k == j) continue;
                bin_pair binned = transform(scene_points[i], scene_points[j], scene_points[k]);
                if (binned.bin_size < 0) continue;
                int uq = round(binned.rx / bin_size), vq = round(binned.ry / bin_size);
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};
                // Look up in hash table and accumulate votes
                auto it = htable.find(quantized_bin);
                if (it != htable.end()) {
                    for (hrow* hr : it->second) {
                        vote_index vi = {{hr->model_id, hr->basis}, {i, j}};
                        vote_counter[vi]++;
                    }
                }
            }
        }
    }
    return vote_counter;
}

// ================================
// Save and load hash table
// ================================

// Save hash table to file for persistence (binary format)
void save_hash_to_file_binary(const hash_table& htable, const std::string& path) {
    std::ofstream ofs(path);
    boost::archive::text_oarchive oa(ofs);
    oa << htable;
}

// Load hash table from file (binary format) 
hash_table load_hash_from_file_binary(const std::string& path) {
    std::ifstream ifs(path);
    boost::archive::text_iarchive ia(ifs);
    hash_table htable;
    ia >> htable;
    return htable;
}



// ================================
// Process annotation
// ================================
model process_annotation(const json& annots) {
    // Get first annotation and extract model ID
    auto& first_annot = annots[0];
    int model_id = first_annot["id"];

    // Get segmentation coordinates
    auto segmentation = first_annot["segmentation"].get<std::vector<std::vector<double>>>();
    const std::vector<double>& coords = segmentation[0];  // Assume only one polygon
    int num_points = coords.size() / 2;

    // Create and populate model struct
    model m;
    m.model_id = model_id;
    m.len = num_points;
    m.points = new point[num_points];

    // Extract x,y coordinates
    for (int i = 0; i < num_points; ++i) {
        m.points[i] = {
            coords[2 * i],      // x coordinate
            coords[2 * i + 1]   // y coordinate
        };
    }

    return m;
}




// ================================
// Process votes and find winner
// ================================
void process_votes_and_find_winner(const votes& v, const std::map<int, std::string>& category_names) {
    
    // Count votes per model and find winner
    std::map<int, int> model_votes;
    
    for (auto& [vi, count] : v) {
        model_votes[vi.row.model_id] += count;
    }

    // Print results and find winner
    int max_votes = 0;
    int winning_model_id = -1;
    for (auto& [model_id, total_votes] : model_votes) {
        std::string category = category_names.at(model_id);
        //std::cout << "Model ID: " << model_id << " (" << category << ") - Total votes: " << total_votes << std::endl;
        if (total_votes > max_votes) {
            max_votes = total_votes;
            winning_model_id = model_id;
        }
    }

    if (winning_model_id != -1) {
        std::cout << "\nFinal winner is Model ID: " << winning_model_id 
                  << " (" << category_names.at(winning_model_id) << ") with " 
                  << max_votes << " votes" << std::endl;
    }
}



// ================================
// Main function
// ================================

// Main function implementing offline model building and online matching
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./program [offline|online]" << std::endl;
        return 1;
    }

    //Mode
    std::string mode = argv[1];


    // ===============================================
    //Paths
    // ===============================================
    // File/Folder paths
    std::string base_dir = "data_artificical/";
    std::string image_dir = base_dir + "images/";
    std::string annot_path = base_dir + "200_annotations.json";

    //Hash path
    std::string hash_path_binary = "master_hash";

    // ===============================================
    // Parameters    
    // ===============================================
    const int NUM_TEST_IMAGES=30;      //Number of images applied for testing/online matching
    const int MAX_POINTS_TRAIN=70;     //Max points for training
    const int MAX_POINTS_TEST=100;     //Max points for testing
    double bin_size = 0.0001; //Bin size

    // ===============================================
    // Transformation parameters
    // ===============================================
    double tx = 30.0; // Translation: Move model by tx units left/right
    double ty = -20.0; //Trasnlation: Move up/down by ty units

    double center_x = 6.0;  // Center of rotation center
    double center_y = 6.0; // Center of rotation center

    //double angle = 0.0;  // No rotation
    //double angle = M_PI / 36.0;  // 5 degree rotation (pi/36 radians)
    //double angle = M_PI / 18.0;  // 10 degree rotation (pi/18 radians)
    double angle = M_PI / 12.0;  // 15 degree rotation (pi/12 radians)
    //double angle = M_PI / 9.0;   // 20 degree rotation (pi/9 radians)
    //double angle = M_PI / 7.2;   // 25 degree rotation (pi/7.2 radians)
    //double angle = M_PI / 6.0;   // 30 degree rotation (pi/6 radians)
    //double angle = M_PI / 5.14;  // 35 degree rotation (pi/5.14 radians)
    //double angle = M_PI / 4.5;   // 40 degree rotation (pi/4.5 radians)
    //double angle = M_PI / 4.0;   // 45 degree rotation (pi/4 radians)
    //double angle = M_PI / 3.6;   // 50 degree rotation (pi/3.6 radians)

    double scale=0.5;  //Scale

    // ===============================================

    std::ifstream annot_file(annot_path);
    json annotations;
    annot_file >> annotations;

    // Build category name lookup
    std::map<int, std::string> category_names;
    for (auto& [img_file, annots] : annotations.items()) {
        int model_id = annots[0]["id"];
        std::string category = annots[0]["category_name"];
        category_names[model_id] = category;
    }


    // ================================
    // Offline model building
    // ================================

    if (mode == "offline") {

        //TODO: Start the timer and perfroamnce measurement

        // Initialize hash table, processed models and image count
        hash_table master_hash;
        std::vector<model> processed_models;
        int image_count = 0;

        // First loop - Process points and get max points
        for (auto& [img_file, annots] : annotations.items()) {
            model m = process_annotation(annots);
            m = get_max_points(m, MAX_POINTS_TRAIN);
            processed_models.push_back(m);
        }


        // ===============================================
        //Start Maximilan 
        // ===============================================


        init_tsc();  // Optional, safe to call before timing
        myInt64 start = start_tsc();

        // ===============================================
        // Second loop - Build hash tables and merge
        // ===============================================

        // ===============================================
        // Baseline:
        // ===============================================

        for (auto& m : processed_models) {
            hash_table small = build_TRS_hash(m, bin_size);
            for (auto& [key, val] : small)
                master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
            delete[] m.points;
            image_count++;
            std::cout << "Processed image " << image_count << std::endl;
        }

        // ===============================================
        // Optimized_1:
        // ===============================================

        // for (auto& m : processed_models) {
        //     hash_table small = build_TRS_hash_optimized_1(m, bin_size);

        //     for (auto& [key, val] : small) {
        //         auto& dst = master_hash[key];
        //         dst.insert(dst.end(), std::make_move_iterator(val.begin()), std::make_move_iterator(val.end()));
        //     }

        //     delete[] m.points;
        //     ++image_count;
        //     std::cout << "Processed image " << image_count << std::endl;

        // }

        // ===============================================
            // Optimized_2:
        // ===============================================

        // std::vector<hrow> global_hrow_pool;
        // global_hrow_pool.reserve(MAX_POINTS_TRAIN * MAX_POINTS_TRAIN * processed_models.size());

        // for (auto& m : processed_models) {
        //     hash_table small = build_TRS_hash_optimized_2(m, bin_size, global_hrow_pool);
        //     for (auto& [key, val] : small) {
        //         master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
        //     }
        //     delete[] m.points;
        //     ++image_count;
        //     std::cout << "Processed image " << image_count << std::endl;
        // }

        // ===============================================
        // Optimized_3:
        // ===============================================

        // std::vector<hrow> global_hrow_pool;
        // global_hrow_pool.reserve(MAX_POINTS_TRAIN * MAX_POINTS_TRAIN * processed_models.size());

        // for (auto& m : processed_models) {
        //     hash_table small = build_TRS_hash_optimized_3(m, bin_size, global_hrow_pool);  // pass by reference

        //     for (auto& [key, val] : small) {
        //         master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
        //     }

        //     delete[] m.points;
        //     ++image_count;
        //     std::cout << "Processed image " << image_count << std::endl;
        // }

        // ===============================================
        // Optimized_4:
        // ===============================================

        // std::vector<hrow> global_hrow_pool;
        // global_hrow_pool.reserve(MAX_POINTS_TRAIN * MAX_POINTS_TRAIN * processed_models.size());

        // for (auto& m : processed_models) {
        //     hash_table small = build_TRS_hash_optimized_4(m, bin_size, global_hrow_pool);  // pass by reference

        //     for (auto& [key, val] : small) {
        //         master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
        //     }

        //     delete[] m.points;
        //     ++image_count;
        //     std::cout << "Processed image " << image_count << std::endl;
        // }

        // Stop the timer and print the performance
        // ===============================================  

        myInt64 cycles = stop_tsc(start);
        std::cout << "Cycles for build_TRS_hash_... : " << cycles << std::endl;  

        // ===============================================
        // End Maximilan
        // ===============================================

        
        // Save hash table to file
        save_hash_to_file_binary(master_hash, hash_path_binary);

        // Free all dynamically allocated hrow pointers
        // for (auto& [key, entries] : master_hash) {
        //     for (hrow* ptr : entries) {
        //         delete ptr;
        //     }
        // }

        std::cout << "Saved binary hash to " << hash_path_binary << std::endl;
    }


    // ================================
    // Online model matching
    // ================================

    else if (mode == "online") {

        // Load hash table and match test image
        if (!fs::exists(hash_path_binary)) {
            std::cerr << "Hash file not found." << std::endl;
            return 1;
        }
        hash_table htable = load_hash_from_file_binary(hash_path_binary);


        //TODO: Start the timer and perfroamnce measurement, for perfroamnce we should comment out the visualization


        // Process first num_test_images annotations
        int count = 0;
        for (auto& [img_file, test_annot] : annotations.items()) {
            if (count >= NUM_TEST_IMAGES) break;

            //std::cout << "\nProcessing image " << img_file << " (" << count + 1 << "/10)" << std::endl;

            // Parse annotation data
            model test_model = process_annotation(test_annot);
            int width = test_annot[0]["width"];
            int height = test_annot[0]["height"];
            int model_id = test_annot[0]["id"];

            // Max points
            test_model = get_max_points(test_model, MAX_POINTS_TEST);

            // Visualize the points in the model
            //visualize_model(test_model,width,height,"test_model");

            // Apply all transformations to the test model
            transform_model(test_model, tx, ty, center_x, center_y, angle, scale);

            // Visualize the points in the model
            //visualize_model(test_model,width,height,"test_model_after_transform");

            votes v = match_scene_TRS(test_model.points, test_model.len, htable, bin_size);

            // Call function to process votes and find winner
            process_votes_and_find_winner(v, category_names);
            
            //print  model id
            std::cout << "Ground truth Model ID: " << model_id << std::endl;

            // Clean up
            delete[] test_model.points;
            count++;
        }

        //TODO: Stop the timer and print the performance
    }
    return 0;
}
