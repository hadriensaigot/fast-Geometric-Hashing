// Required includes for data structures, OpenCV functionality, and file handling
#include <unordered_map>
#include <chrono>
#include <map>
#include <immintrin.h>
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
#include <boost/container_hash/hash.hpp>
#include <boost/functional/hash.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <boost/archive/text_iarchive.hpp>
#include <boost/serialization/map.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/unordered_map.hpp>
#include <boost/serialization/serialization.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <memory>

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


namespace boost {

    // for boost::unordered_flat_map
    template<> struct hash<bin_pair> {
        std::size_t operator()(const bin_pair& bp) const {
            std::size_t seed = 0;
            boost::hash_combine(seed, static_cast<int>(bp.rx));
            boost::hash_combine(seed, static_cast<int>(bp.ry));
            return seed;
        }
    };

    namespace serialization {

        template<class Archive, class Key, class T>
        void save(Archive & ar, const boost::unordered_flat_map<Key, T> &map, const unsigned int version) {
            size_t size = map.size();
            ar & size;
            for (const auto &item : map) {
                ar & item;
            }
        }

        template<class Archive, class Key, class T>
        void load(Archive & ar, boost::unordered_flat_map<Key, T> &map, const unsigned int version) {
            size_t size;
            ar & size;
            for (size_t i = 0; i < size; ++i) {
                std::pair<Key, T> item;
                ar & item;
                map.insert(item);
            }
        }

        template<class Archive, class Key, class T>
        void serialize(Archive & ar, boost::unordered_flat_map<Key, T> &map, const unsigned int version) {
            boost::serialization::split_free(ar, map, version);
        }

    }
}

// ================================
// Data structures
// ================================

// Main data structures for geometric hashing
// typedef std::unordered_map<bin_pair, std::vector<hrow*>> hash_table;  // Hash table mapping transformed coords to model points
typedef boost::unordered_flat_map<bin_pair, std::vector<hrow*>> hash_table;  // Hash table mapping transformed coords to model points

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
// Equality operator for vote_index
bool operator==(const vote_index& a, const vote_index& b) {
    return a.row.model_id == b.row.model_id &&
           a.row.basis.i == b.row.basis.i &&
           a.row.basis.j == b.row.basis.j &&
           a.ij.i == b.ij.i &&
           a.ij.j == b.ij.j;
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

// ================================
// Match scene points against hash table
// ================================

// Returns votes for potential matches
votes match_scene_TRS_original(point* scene_points, int m, hash_table& htable, double bin_size) {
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
// This version does match the output of the original version, but is slower than the original version.
votes match_scene_TRS_c(point* scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    double inv_bin_size = 1.0 / bin_size;
    const int BLOCK_SIZE = 8;

    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            point p1 = scene_points[i];
            point p2 = scene_points[j];
            double mx = 0.5 * (p1.x + p2.x);
            double my = 0.5 * (p1.y + p2.y);
            double dx = p2.x - p1.x;
            double dy = p2.y - p1.y;
            double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;
            double angle = std::atan2(dy, dx);
            double cosA = std::cos(-angle);
            double sinA = std::sin(-angle);
            double sf = 2.0 / len;

            for (int k_start = 0; k_start < m; k_start += BLOCK_SIZE) {
                int k_end = std::min(k_start + BLOCK_SIZE, m);
                for (int k = k_start; k < k_end; k++) { // Process each k individually
                    if (k == i || k == j) continue;

                    point p = scene_points[k];
                    double tx = p.x - mx;
                    double ty = p.y - my;
                    double rx = tx * cosA - ty * sinA;
                    double ry = tx * sinA + ty * cosA;
                    double rx_scaled = rx * sf;
                    double ry_scaled = ry * sf;
                    int uq = std::round(rx_scaled * inv_bin_size);
                    int vq = std::round(ry_scaled * inv_bin_size);
                    bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};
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
    }
    return vote_counter;
}

const int ANGLE_BINS = 3600;
double cos_lookup[ANGLE_BINS];
double sin_lookup[ANGLE_BINS];
bool lookup_initialized = false;

void initialize_lookup() {
    if (lookup_initialized) return;
    double deg_to_rad = M_PI / 180.0;
    for (int i = 0; i < ANGLE_BINS; i++) {
        double angle_deg = (i * 0.1);
        double angle_rad = angle_deg * deg_to_rad;
        cos_lookup[i] = std::cos(angle_rad);
        sin_lookup[i] = std::sin(angle_rad);
    }
    lookup_initialized = true;
}
// Because of the lookup it does not correctly caluculate the same output, so is wrong
votes match_scene_TRS_v_and_lookup(point* scene_points, int m, hash_table& htable, double bin_size) {
    initialize_lookup();

    votes vote_counter;
    double inv_bin_size = 1.0 / bin_size;
    const int BLOCK_SIZE = 8;
    const int VECTOR_SIZE = 4;

    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            point p1 = scene_points[i];
            point p2 = scene_points[j];
            double mx = 0.5 * (p1.x + p2.x);
            double my = 0.5 * (p1.y + p2.y);
            double dx = p2.x - p1.x;
            double dy = p2.y - p1.y;
            double len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-12) continue;
            double angle = std::atan2(dy, dx);
            double angle_deg = angle * (180.0 / M_PI);
            if (angle_deg < 0) angle_deg += 360.0;
            int bin = static_cast<int>(angle_deg * 10.0) % ANGLE_BINS;
            double cosA = cos_lookup[bin];
            double sinA = -sin_lookup[bin];
            double sf = 2.0 / len;
            double sf_inv_bin = sf * inv_bin_size;

            for (int k_start = 0; k_start < m; k_start += BLOCK_SIZE) {
                int k_end = std::min(k_start + BLOCK_SIZE, m);
                int k;
                for (k = k_start; k <= k_end - VECTOR_SIZE; k += VECTOR_SIZE) {
                    double px[4], py[4];
                    for (int v = 0; v < VECTOR_SIZE; v++) {
                        if (k + v == i || k + v == j) {
                            px[v] = 0.0; py[v] = 0.0;
                        } else {
                            px[v] = scene_points[k + v].x;
                            py[v] = scene_points[k + v].y;
                        }
                    }

                    __m256d px_vec = _mm256_loadu_pd(px);
                    __m256d py_vec = _mm256_loadu_pd(py);
                    __m256d mx_vec = _mm256_set1_pd(mx);
                    __m256d tx_vec = _mm256_sub_pd(px_vec, mx_vec);
                    __m256d my_vec = _mm256_set1_pd(my);
                    __m256d ty_vec = _mm256_sub_pd(py_vec, my_vec);
                    __m256d cosA_vec = _mm256_set1_pd(cosA);
                    __m256d sinA_vec = _mm256_set1_pd(sinA);
                    __m256d rx1_vec = _mm256_mul_pd(tx_vec, cosA_vec);
                    __m256d rx2_vec = _mm256_mul_pd(ty_vec, sinA_vec);
                    __m256d rx_vec = _mm256_sub_pd(rx1_vec, rx2_vec);
                    __m256d ry1_vec = _mm256_mul_pd(tx_vec, sinA_vec);
                    __m256d ry2_vec = _mm256_mul_pd(ty_vec, cosA_vec);
                    __m256d ry_vec = _mm256_add_pd(ry1_vec, ry2_vec);
                    __m256d sf_vec = _mm256_set1_pd(sf);
                    __m256d rx_scaled_vec = _mm256_mul_pd(rx_vec, sf_vec);
                    __m256d ry_scaled_vec = _mm256_mul_pd(ry_vec, sf_vec);

                    double rx_scaled[4], ry_scaled[4];
                    _mm256_storeu_pd(rx_scaled, rx_scaled_vec);
                    _mm256_storeu_pd(ry_scaled, ry_scaled_vec);

                    for (int v = 0; v < VECTOR_SIZE; v++) {
                        if (k + v == i || k + v == j) continue;
                        double rx_s = rx_scaled[v];
                        double ry_s = ry_scaled[v];
                        int uq = std::round(rx_s * inv_bin_size);
                        int vq = std::round(ry_s * inv_bin_size);
                        bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};
                        auto it = htable.find(quantized_bin);
                        if (it != htable.end()) {
                            for (hrow* hr : it->second) {
                                vote_index vi = {{hr->model_id, hr->basis}, {i, j}};
                                vote_counter[vi]++;
                            }
                        }
                    }
                }

                for (; k < k_end; k++) {
                    if (k == i || k == j) continue;
                    point p = scene_points[k];
                    double tx = p.x - mx;
                    double ty = p.y - my;
                    double rx = tx * cosA - ty * sinA;
                    double ry = tx * sinA + ty * cosA;
                    int uq = std::round(rx * sf_inv_bin);
                    int vq = std::round(ry * sf_inv_bin);
                    bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};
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
    }
    return vote_counter;
}
//Best one with average speedup of 1.5x compared to the original version using our new hash table.
votes match_scene_TRS(point* scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    
    // Stage 1: Basic C Optimizations - Precompute invariants
    const double inv_bin_size = 1.0 / bin_size;
    const int BLOCK_SIZE = 8;
    const int VECTOR_SIZE = 4;
    
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            // Stage 1: Precompute transformation parameters (loop invariants)
            const point p1 = scene_points[i];
            const point p2 = scene_points[j];
            const double mx = 0.5 * (p1.x + p2.x);
            const double my = 0.5 * (p1.y + p2.y);
            const double dx = p2.x - p1.x;
            const double dy = p2.y - p1.y;
            
            // Stage 1: Strength reduction - use sqrt instead of hypot for better vectorization
            const double len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-12) continue;
            
            // Stage 1: Precompute trigonometric values
            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double sf = 2.0 / len;
            
            // Stage 2: Loop blocking for better cache locality
            for (int k_start = 0; k_start < m; k_start += BLOCK_SIZE) {
                const int k_end = std::min(k_start + BLOCK_SIZE, m);
                
                // Stage 4: Manual AVX2 vectorization for main loop
                int k;
                for (k = k_start; k <= k_end - VECTOR_SIZE; k += VECTOR_SIZE) {
                    // Stage 3: Structure of Arrays - load coordinates separately
                    alignas(32) double px[VECTOR_SIZE], py[VECTOR_SIZE];
                    bool valid[VECTOR_SIZE];
                    
                    // Load and validate points
                    for (int v = 0; v < VECTOR_SIZE; v++) {
                        valid[v] = (k + v < k_end) && (k + v != i) && (k + v != j);
                        if (valid[v]) {
                            px[v] = scene_points[k + v].x;
                            py[v] = scene_points[k + v].y;
                        } else {
                            px[v] = 0.0;
                            py[v] = 0.0;
                        }
                    }
                    
                    // Stage 4: AVX2 intrinsics for vectorized computation
                    const __m256d px_vec = _mm256_load_pd(px);
                    const __m256d py_vec = _mm256_load_pd(py);
                    const __m256d mx_vec = _mm256_set1_pd(mx);
                    const __m256d my_vec = _mm256_set1_pd(my);
                    const __m256d cosA_vec = _mm256_set1_pd(cosA);
                    const __m256d sinA_vec = _mm256_set1_pd(sinA);
                    const __m256d sf_vec = _mm256_set1_pd(sf);
                    const __m256d inv_bin_vec = _mm256_set1_pd(inv_bin_size);
                    
                    // Stage 3: Static Single Assignment form
                    const __m256d tx_vec = _mm256_sub_pd(px_vec, mx_vec);
                    const __m256d ty_vec = _mm256_sub_pd(py_vec, my_vec);
                    
                    // Rotation transformation: rx = tx * cosA - ty * sinA
                    const __m256d rx_part1 = _mm256_mul_pd(tx_vec, cosA_vec);
                    const __m256d rx_part2 = _mm256_mul_pd(ty_vec, sinA_vec);
                    const __m256d rx_vec = _mm256_sub_pd(rx_part1, rx_part2);
                    
                    // Rotation transformation: ry = tx * sinA + ty * cosA
                    const __m256d ry_part1 = _mm256_mul_pd(tx_vec, sinA_vec);
                    const __m256d ry_part2 = _mm256_mul_pd(ty_vec, cosA_vec);
                    const __m256d ry_vec = _mm256_add_pd(ry_part1, ry_part2);
                    
                    // Scale and quantize
                    const __m256d rx_scaled = _mm256_mul_pd(rx_vec, sf_vec);
                    const __m256d ry_scaled = _mm256_mul_pd(ry_vec, sf_vec);
                    const __m256d rx_quantized = _mm256_mul_pd(rx_scaled, inv_bin_vec);
                    const __m256d ry_quantized = _mm256_mul_pd(ry_scaled, inv_bin_vec);
                    
                    // Store results for processing
                    alignas(32) double rx_vals[VECTOR_SIZE], ry_vals[VECTOR_SIZE];
                    _mm256_store_pd(rx_vals, rx_quantized);
                    _mm256_store_pd(ry_vals, ry_quantized);
                    
                    // Process each vectorized result
                    for (int v = 0; v < VECTOR_SIZE; v++) {
                        if (!valid[v]) continue;
                        
                        // Stage 1: Strength reduction - use round directly
                        const int uq = static_cast<int>(std::round(rx_vals[v]));
                        const int vq = static_cast<int>(std::round(ry_vals[v]));
                        const bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};
                        
                        // Stage 2: Minimize hash table lookups
                        const auto it = htable.find(quantized_bin);
                        if (it != htable.end()) {
                            // Stage 2: Cache-friendly vote accumulation
                            for (const hrow* hr : it->second) {
                                const vote_index vi = {{hr->model_id, hr->basis}, {i, j}};
                                ++vote_counter[vi];  // Stage 1: Use pre-increment
                            }
                        }
                    }
                }
                
                // Stage 2: Cleanup loop for remaining points
                for (; k < k_end; k++) {
                    if (k == i || k == j) continue;
                    
                    // Stage 3: SSA form for scalar cleanup
                    const point p = scene_points[k];
                    const double tx = p.x - mx;
                    const double ty = p.y - my;
                    const double rx = tx * cosA - ty * sinA;
                    const double ry = tx * sinA + ty * cosA;
                    const double rx_scaled = rx * sf;
                    const double ry_scaled = ry * sf;
                    
                    // Stage 1: Combined scaling and quantization
                    const int uq = static_cast<int>(std::round(rx_scaled * inv_bin_size));
                    const int vq = static_cast<int>(std::round(ry_scaled * inv_bin_size));
                    const bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};
                    
                    const auto it = htable.find(quantized_bin);
                    if (it != htable.end()) {
                        for (const hrow* hr : it->second) {
                            const vote_index vi = {{hr->model_id, hr->basis}, {i, j}};
                            ++vote_counter[vi];
                        }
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
void process_votes_and_find_winner_original(const votes& v, const std::map<int, std::string>& category_names) {
    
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
//Worse than the original and the last one.
void process_votes_and_find_winner2(const votes& v, const std::map<int, std::string>& category_names) {
    // Stage 2: Single-pass aggregation and winner selection
    std::map<int, int> model_votes;
    int max_votes = 0;
    int winning_model_id = -1;

    // Stage 1: Aggregate votes
    for (const auto& [vi, count] : v) {
        int model_id = vi.row.model_id;
        model_votes[model_id] += count;
        // Stage 2: Update winner in-place
        if (model_votes[model_id] > max_votes) {
            max_votes = model_votes[model_id];
            winning_model_id = model_id;
        }
    }

    // Stage 1: Minimize string lookups
    if (winning_model_id != -1) {
        const auto& category = category_names.at(winning_model_id); // Single lookup
        std::cout << "\nFinal winner is Model ID: " << winning_model_id 
                  << " (" << category << ") with " 
                  << max_votes << " votes" << std::endl;
    }
}
// This version is better for larger images but for smaller images optimization overhead outweighs the benefits.
// up to 1.2 speedup for larger images, but still it may be better to just use the original version.
void process_votes_and_find_winner(const votes& v, const std::map<int, std::string>& category_names) {
    // Stage 1: Single-pass aggregation with in-place winner tracking
    std::map<int, int> model_votes;
    int max_votes = 0;
    int winning_model_id = -1;
    
    // Stage 2: Cache-friendly iteration with const references
    for (const auto& vote_entry : v) {
        const int model_id = vote_entry.first.row.model_id;
        const int count = vote_entry.second;
        
        // Stage 1: Strength reduction - accumulate and check in one operation
        const int new_total = (model_votes[model_id] += count);
        
        // Stage 2: Branch prediction optimization - likely branch first
        if (__builtin_expect(new_total > max_votes, 0)) {
            max_votes = new_total;
            winning_model_id = model_id;
        }
    }
    
    // Stage 1: Single hash table lookup
    if (__builtin_expect(winning_model_id != -1, 1)) {
        // Stage 2: Minimize string operations
        const auto category_it = category_names.find(winning_model_id);
        if (category_it != category_names.end()) {
            std::cout << "\nFinal winner is Model ID: " << winning_model_id 
                      << " (" << category_it->second << ") with " 
                      << max_votes << " votes" << std::endl;
        }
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
    const int NUM_TEST_IMAGES=5;      //Number of images applied for testing/online matching
    const int MAX_POINTS_TRAIN=70;     //Max points for training
    const int MAX_POINTS_TEST=200;     //Max points for testing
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


        // Second loop - Build hash tables and merge
        for (auto& m : processed_models) {
            hash_table small = build_TRS_hash(m, bin_size);
            for (auto& [key, val] : small)
                master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
            delete[] m.points;
            image_count++;
            std::cout << "Processed image " << image_count << std::endl;
        }

        //TODO: Stop the timer and print the performance

        // Save hash table to file
        save_hash_to_file_binary(master_hash, hash_path_binary);
        std::cout << "Saved binary hash to " << hash_path_binary << std::endl;
    }


    // ================================
    // Online model matching
    // ================================

    else if (mode == "online") {
    if (!fs::exists(hash_path_binary)) {
        std::cerr << "Hash file not found." << std::endl;
        return 1;
    }
    hash_table htable = load_hash_from_file_binary(hash_path_binary);

    std::ofstream log_file("timing_results.txt", std::ios::app);
    if (!log_file.is_open()) {
        std::cerr << "Error: Could not open timing_results.txt" << std::endl;
        return 1;
    }

    int count = 0;
    for (auto& [img_file, test_annot] : annotations.items()) {
        if (count >= NUM_TEST_IMAGES) break;

        std::cout << "\nProcessing image " << img_file << " (" << count + 1 << "/" << NUM_TEST_IMAGES << ")" << std::endl;
        log_file << "\nProcessing image " << img_file << " (" << count + 1 << "/" << NUM_TEST_IMAGES << ")" << std::endl;

        model test_model = process_annotation(test_annot);
        int width = test_annot[0]["width"];
        int height = test_annot[0]["height"];
        int model_id = test_annot[0]["id"];

        test_model = get_max_points(test_model, MAX_POINTS_TEST);
        transform_model(test_model, tx, ty, center_x, center_y, angle, scale);

        // Time original match_scene_TRS
        auto start = std::chrono::high_resolution_clock::now();
        votes v_original = match_scene_TRS_original(test_model.points, test_model.len, htable, bin_size);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration = end - start;
        double time_original = duration.count();
        if (time_original < 0) {
            std::cerr << "Warning: Negative time for original: " << time_original << std::endl;
            time_original = 0.0;
        }
        std::cout << "Original match_scene_TRS took " << time_original << " seconds" << std::endl;
        log_file << "Original match_scene_TRS took " << time_original << " seconds" << std::endl;

        // Time optimized match_scene_TRS
        start = std::chrono::high_resolution_clock::now();
        votes v_optimized = match_scene_TRS(test_model.points, test_model.len, htable, bin_size);
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        double time_optimized = duration.count();
        if (time_optimized < 0) {
            std::cerr << "Warning: Negative time for optimized: " << time_optimized << std::endl;
            time_optimized = 0.0;
        }
        std::cout << "Optimized match_scene_TRS took " << time_optimized << " seconds" << std::endl;
        log_file << "Optimized match_scene_TRS took " << time_optimized << " seconds" << std::endl;

        // Verify match_scene_TRS outputs
        if (v_original == v_optimized) {
            std::cout << "match_scene_TRS outputs match!" << std::endl;
            log_file << "match_scene_TRS outputs match!" << std::endl;
        } else {
            std::cout << "match_scene_TRS outputs differ!" << std::endl;
            log_file << "match_scene_TRS outputs differ!" << std::endl;
        }

        // Time original process_votes_and_find_winner
        start = std::chrono::high_resolution_clock::now();
        process_votes_and_find_winner_original(v_original, category_names);
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        double time_votes_original = duration.count();
        if (time_votes_original < 0) {
            std::cerr << "Warning: Negative time for original votes: " << time_votes_original << std::endl;
            time_votes_original = 0.0;
        }
        std::cout << "Original process_votes_and_find_winner took " << time_votes_original << " seconds" << std::endl;
        log_file << "Original process_votes_and_find_winner took " << time_votes_original << " seconds" << std::endl;

        // Time optimized process_votes_and_find_winner
        start = std::chrono::high_resolution_clock::now();
        process_votes_and_find_winner(v_optimized, category_names);
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        double time_votes_optimized = duration.count();
        if (time_votes_optimized < 0) {
            std::cerr << "Warning: Negative time for optimized votes: " << time_votes_optimized << std::endl;
            time_votes_optimized = 0.0;
        }
        std::cout << "Optimized process_votes_and_find_winner took " << time_votes_optimized << " seconds" << std::endl;
        log_file << "Optimized process_votes_and_find_winner took " << time_votes_optimized << " seconds" << std::endl;

        std::cout << "Ground truth Model ID: " << model_id << std::endl;
        log_file << "Ground truth Model ID: " << model_id << std::endl;

        delete[] test_model.points;
        count++;
        }

    log_file.close();
    }
    return 0;
    }
