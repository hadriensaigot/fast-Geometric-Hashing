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
#include <immintrin.h>  // AVX2 intrinsics
#include <random>

using json = nlohmann::json;
namespace fs = std::filesystem;

#define MODEL_POINTS(m) (m.points.data())
#define MODEL_LEN(m) (m.points.size())
#define MODEL_FREE(m) /* no-op */
#define MODEL_SET_LEN(m, N);
#define MODEL_ALLOC(m, N) m.points.resize(N);


#if   OPT_LEVEL == 1
  #define BUILD_TRS_HASH_OPT  build_TRS_hash_opt1
  #define GET_MAX_POINTS_OPT  get_max_points_opt1
  #define TRANSFORM_MODEL_OPT transform_model_opt1
  #define MATCH_SCENE_TRS_OPT match_scene_TRS_opt1
#elif OPT_LEVEL == 2
  #define BUILD_TRS_HASH_OPT  build_TRS_hash_opt2
  #define GET_MAX_POINTS_OPT  get_max_points_opt1
  #define TRANSFORM_MODEL_OPT transform_model_opt1
  #define MATCH_SCENE_TRS_OPT match_scene_TRS_opt2
#elif OPT_LEVEL == 3
  #define BUILD_TRS_HASH_OPT  build_TRS_hash_opt3
  #define GET_MAX_POINTS_OPT  get_max_points_opt1
  #define TRANSFORM_MODEL_OPT transform_model_opt1
  #define MATCH_SCENE_TRS_OPT match_scene_TRS_opt3
#elif OPT_LEVEL == 4
  #define BUILD_TRS_HASH_OPT  build_TRS_hash_opt4
  #define GET_MAX_POINTS_OPT  get_max_points_opt1
  #define TRANSFORM_MODEL_OPT transform_model_opt1
  #define MATCH_SCENE_TRS_OPT match_scene_TRS_opt4
#else
  #define BUILD_TRS_HASH_OPT  build_TRS_hash
  #define GET_MAX_POINTS_OPT  get_max_points
  #define TRANSFORM_MODEL_OPT transform_model
  #define MATCH_SCENE_TRS_OPT match_scene_TRS
#endif




// ================================
// Structs 
// ================================

// Basic 2D point structure
typedef struct {
    double x;        
    double y;        
} point;

// Structure to represent a model with its points and metadata
typedef  struct {
    int model_id;                  // Unique ID
    std::vector<point> points;     // Automatically managed array
}model;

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
    // for a different version of votes using  boost::unordered_flat_map , which improves performance a little (1.2x) compared to std:: map
    template<> struct hash<vote_index> {
        std::size_t operator()(const vote_index& vi) const {
            std::size_t seed = 0;
            boost::hash_combine(seed, vi.row.model_id);
            boost::hash_combine(seed, vi.row.basis.i);
            boost::hash_combine(seed, vi.row.basis.j);
            boost::hash_combine(seed, vi.ij.i);
            boost::hash_combine(seed, vi.ij.j);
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
typedef boost::unordered_flat_map<bin_pair, std::vector<hrow*>> hash_table;  // Hash table mapping transformed coords to model points

//typedef std::map<vote_index, int> votes;  // Vote counter for matching
typedef boost::unordered_flat_map<vote_index, int> votes;   // replacement that ups performance by circa 1.2x, Mohamed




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
    for (int i = 0; i < MODEL_LEN(m); ++i) {
        point p = m.points[i];

        // Translate
        if (tx != 0.0 || ty != 0.0) p = translate_point(p, tx, ty);

        // Rotate
        if (angle_rad != 0.0) p = rotate_around(p, {center_x, center_y}, angle_rad);

        // Scale relative to basis points
        if (scaling != 1.0 ) {
            // Use first two points as basis if available
            if (MODEL_LEN(m)>= 2) {
                p = scale_point_relative(p, basis1, basis2, scaling); // Assuming uniform scaling for now
            }
        }

        m.points[i] = p;
    }
}

void transform_model_opt1(model& m, double tx = 0.0, double ty = 0.0,
                     double center_x = 0.0, double center_y = 0.0,
                     double angle_rad = 0.0, double scaling = 1.0) {

    bool do_scale = (scaling != 1.0 && MODEL_LEN(m) >= 2);
    point basis1, basis2;

    if (do_scale) {
        basis1 = m.points[0];
        basis2 = m.points[1];
    }

    double cos_angle = std::cos(angle_rad);
    double sin_angle = std::sin(angle_rad);

    for (auto& p : m.points) {
        double x = p.x;
        double y = p.y;

        // Translate
        if ((tx != 0.0 || ty != 0.0)) {
            x += tx;
            y += ty;
        }

        // Rotate around center 
        if ((angle_rad != 0.0)) {
            double original_x = x;  // Store original x before modification
            x = (original_x - center_x) * cos_angle - (y - center_y) * sin_angle + center_x;
            y = (original_x - center_x) * sin_angle + (y - center_y) * cos_angle + center_y;
            //   ^ Now uses original x value
        }

        // Scale relative to midpoint of basis points
        if (do_scale) {
            x = (x - 0.5 * (basis1.x + basis2.x)) * scaling + 0.5 * (basis1.x + basis2.x);
            y = (y - 0.5 * (basis1.y + basis2.y)) * scaling + 0.5 * (basis1.y + basis2.y);
        }

        // Write back to point
        p.x = x;
        p.y = y;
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
// equality operator for vote_index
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
    // can be needed if instead of boost::unordered_flat_map I use std::unorderd map, Mohamed
    template<> struct hash<vote_index> {
        size_t operator()(const vote_index& vi) const {
            size_t seed = 0;
            boost::hash_combine(seed, vi.row.model_id);
            boost::hash_combine(seed, vi.row.basis.i);
            boost::hash_combine(seed, vi.row.basis.j);
            boost::hash_combine(seed, vi.ij.i);
            boost::hash_combine(seed, vi.ij.j);
            return seed;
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
    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        point pt = m.points[i];
        cv::Point cv_pt((int)pt.x, (int)pt.y);
        cv::circle(canvas, cv_pt, radius, blue, cv::FILLED);

        if (i > 0) {
            point prev = m.points[i - 1];
            cv::line(canvas, cv::Point((int)prev.x, (int)prev.y), cv_pt, blue, thickness);
        }
    }

    // Optionally close the shape
    if (MODEL_LEN(m) > 1) {
        point first = m.points[0];
        point last = m.points[MODEL_LEN(m) - 1];
        cv::line(canvas, cv::Point((int)last.x, (int)last.y), cv::Point((int)first.x, (int)first.y), blue, thickness);
    }

    // Display the result
    cv::imshow(window_name, canvas);
    cv::waitKey(0);
}

model get_max_points(const model& m, int max_points) {
    model result;
    result.model_id = m.model_id;
    MODEL_ALLOC(result,max_points);

    // If we already have fewer points than max_points, just copy them
    if (MODEL_LEN(m) <= max_points) {
        MODEL_ALLOC(result,MODEL_LEN(m));
        for (int i = 0; i < MODEL_LEN(m); i++) {
            result.points[i] = m.points[i];
        }
        return result;
    }

    // Calculate stride to get evenly distributed points
    double stride = (double)MODEL_LEN(m)/ max_points;

    // Sample points at regular intervals
    for (int i = 0; i < max_points; i++) {
        int idx = (int)(i * stride);
        // Ensure we don't go out of bounds
        if (idx >= MODEL_LEN(m)) idx =  MODEL_LEN(m) - 1;
        result.points[i] = m.points[idx];
    }
    return result;
}

// get_max_points should give back like similar distributed points aloing the segmentation points, so when we only want 20 points and have 200 it should tzake every 10th
// Takes a model and returns a model with max_points evenly distributed points
model get_max_points_opt1(const model& m, int max_points) {
    model result;
    result.model_id = m.model_id;

    int input_len = MODEL_LEN(m);

    // If we already have fewer points than max_points, just copy them
    if (input_len <= max_points) {
        result.points = m.points;  // vector copy
        return result;
    }

    result.points.reserve(max_points); //avoids initialization
    double stride = static_cast<double>(input_len) / max_points;

    // Sample points at regular intervals
    for (int i = 0; i < max_points; ++i) {
        int idx = std::min(static_cast<int>(i * stride), input_len - 1);
        result.points.push_back(m.points[idx]);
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
void build_TRS_hash(model& m, double bin_size, hash_table& master_hash) {
    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        for (int j = i + 1; j <  MODEL_LEN(m); ++j) {
            point p1 = m.points[i], p2 = m.points[j];

            for (int k = 0; k <  MODEL_LEN(m); ++k) {
                if (k == i || k == j) continue;

                bin_pair binned = transform(p1, p2, m.points[k]);
                if (binned.bin_size < 0) continue;

                int uq = round(binned.rx / bin_size);
                int vq = round(binned.ry / bin_size);
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                hrow* entry = new hrow{m.model_id, {i, j}};
                auto& dst = master_hash[quantized_bin];
                dst.reserve(dst.size() + 1);  // Prevent repeated reallocations
                dst.push_back(entry);
            }
        }
    }
}

void build_TRS_hash_opt1(model& m, double bin_size, hash_table& master_hash) {
    const double inv_bin_size = 1.0 / bin_size;  // Strength reduction

    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        for (int j = i + 1; j <  MODEL_LEN(m); ++j) {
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
            const double scale_factor = 2.0 / len;

            for (int k = 0; k <  MODEL_LEN(m); ++k) {
                if (k == i || k == j) continue;

                const point& p = m.points[k];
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
                auto& dst = master_hash[quantized_bin];
                dst.reserve(dst.size() + 1);  // Avoid multiple reallocations
                dst.push_back(entry);
            }
        }
    }
}


void build_TRS_hash_opt2(model& m, double bin_size, hash_table& master_hash) {
    const double inv_bin_size = 1.0 / bin_size;

    // Pre-allocate memory for points to improve cache locality
    std::vector<double> x_coords( MODEL_LEN(m));
    std::vector<double> y_coords( MODEL_LEN(m));
    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        x_coords[i] = m.points[i].x;
        y_coords[i] = m.points[i].y;
    }

    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        const double p1_x = x_coords[i];
        const double p1_y = y_coords[i];

        for (int j = i + 1; j <  MODEL_LEN(m); ++j) {
            const double p2_x = x_coords[j];
            const double p2_y = y_coords[j];

            // Precompute loop-invariant terms
            const double dx = p2_x - p1_x;
            const double dy = p2_y - p1_y;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1_x + p2_x);
            const double my = 0.5 * (p1_y + p2_y);
            const double scale_factor = 2.0 / len;

            for (int k = 0; k <  MODEL_LEN(m); ++k) {
                if (k == i || k == j) continue;

                if (k + 1 <  MODEL_LEN(m) && k + 1 != i && k + 1 != j) {
                    __builtin_prefetch(&x_coords[k + 1], 0, 1);
                    __builtin_prefetch(&y_coords[k + 1], 0, 1);
                }

                const double tx = x_coords[k] - mx;
                const double ty = y_coords[k] - my;

                double rx = tx * cosA - ty * sinA;
                double ry = tx * sinA + ty * cosA;
                rx *= scale_factor;
                ry *= scale_factor;

                const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                hrow* entry = new hrow{m.model_id, {i, j}};
                auto& dst = master_hash[quantized_bin];
                dst.reserve(dst.size() + 1);
                dst.push_back(entry);
            }
        }
    }
}


void build_TRS_hash_opt3(model& m, double bin_size, hash_table& master_hash) {
    const double inv_bin_size = 1.0 / bin_size;

    // Convert to Structure of Arrays (SoA) for better cache locality and vectorization
    std::vector<double> x_coords( MODEL_LEN(m));
    std::vector<double> y_coords( MODEL_LEN(m));
    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        x_coords[i] = m.points[i].x;
        y_coords[i] = m.points[i].y;
    }

    // Pre-allocate memory for common basis pairs to reduce allocations
    std::vector<hrow*> basis_entries;
    basis_entries.reserve( MODEL_LEN(m) * ( MODEL_LEN(m) - 1) / 2);

    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        const double p1_x = x_coords[i];
        const double p1_y = y_coords[i];

        for (int j = i + 1; j <  MODEL_LEN(m); ++j) {
            const double p2_x = x_coords[j];
            const double p2_y = y_coords[j];

            // Precompute loop-invariant terms
            const double dx = p2_x - p1_x;
            const double dy = p2_y - p1_y;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1_x + p2_x);
            const double my = 0.5 * (p1_y + p2_y);
            const double scale_factor = 2.0 / len;

            // Create basis entry once and reuse
            hrow* basis_entry = new hrow{m.model_id, {i, j}};
            basis_entries.push_back(basis_entry);

            // Process points in batches for better cache utilization
            for (int k = 0; k <  MODEL_LEN(m); ++k) {
                if (k == i || k == j) continue;

                // Prefetch next points
                if (k + 4 <  MODEL_LEN(m)) {
                    __builtin_prefetch(&x_coords[k + 4], 0, 1);
                    __builtin_prefetch(&y_coords[k + 4], 0, 1);
                }

                const double tx = x_coords[k] - mx;
                const double ty = y_coords[k] - my;

                // Manual strength reduction and common subexpression elimination
                const double tx_cosA = tx * cosA;
                const double tx_sinA = tx * sinA;
                const double ty_cosA = ty * cosA;
                const double ty_sinA = ty * sinA;

                const double rx = (tx_cosA - ty_sinA) * scale_factor;
                const double ry = (tx_sinA + ty_cosA) * scale_factor;

                const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                auto& dst = master_hash[quantized_bin];
                if (dst.empty()) {
                    dst.reserve(8); // Preallocate typical size to reduce reallocations
                }
                dst.push_back(basis_entry);
            }
        }
    }
}

void build_TRS_hash_opt4(model& m, double bin_size, hash_table& master_hash) {
    const double inv_bin_size = 1.0 / bin_size;

    // Allocate aligned memory
    double* x_coords = (double*)_mm_malloc( MODEL_LEN(m) * sizeof(double), 32);
    double* y_coords = (double*)_mm_malloc( MODEL_LEN(m) * sizeof(double), 32);

    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        x_coords[i] = m.points[i].x;
        y_coords[i] = m.points[i].y;
    }

    const int vec_size = 4;
    const int aligned_len =  MODEL_LEN(m) - ( MODEL_LEN(m) % vec_size);

    for (int i = 0; i <  MODEL_LEN(m); ++i) {
        const double p1_x = x_coords[i];
        const double p1_y = y_coords[i];

        for (int j = i + 1; j <  MODEL_LEN(m); ++j) {
            const double p2_x = x_coords[j];
            const double p2_y = y_coords[j];

            const double dx = p2_x - p1_x;
            const double dy = p2_y - p1_y;
            const double len = std::hypot(dx, dy);
            if (len < 1e-12) continue;

            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1_x + p2_x);
            const double my = 0.5 * (p1_y + p2_y);
            const double scale_factor = 2.0 / len;

            __m256d cosA_vec = _mm256_set1_pd(cosA);
            __m256d sinA_vec = _mm256_set1_pd(sinA);
            __m256d mx_vec = _mm256_set1_pd(mx);
            __m256d my_vec = _mm256_set1_pd(my);
            __m256d scale_vec = _mm256_set1_pd(scale_factor);
            __m256d inv_bin_vec = _mm256_set1_pd(inv_bin_size);

            hrow* basis_entry = new hrow{m.model_id, {i, j}};

            for (int k = 0; k < aligned_len; k += vec_size) {
                bool skip = false;
                for (int v = 0; v < vec_size; ++v) {
                    if ((k + v) == i || (k + v) == j) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;

                __m256d x = _mm256_load_pd(&x_coords[k]);
                __m256d y = _mm256_load_pd(&y_coords[k]);

                __m256d tx = _mm256_sub_pd(x, mx_vec);
                __m256d ty = _mm256_sub_pd(y, my_vec);

                __m256d rx = _mm256_fmsub_pd(tx, cosA_vec, _mm256_mul_pd(ty, sinA_vec));
                __m256d ry = _mm256_fmadd_pd(tx, sinA_vec, _mm256_mul_pd(ty, cosA_vec));

                rx = _mm256_mul_pd(rx, scale_vec);
                ry = _mm256_mul_pd(ry, scale_vec);

                __m256d rx_scaled = _mm256_mul_pd(rx, inv_bin_vec);
                __m256d ry_scaled = _mm256_mul_pd(ry, inv_bin_vec);

                // SIMD rounding: round to nearest int
                __m256d rx_rounded = _mm256_round_pd(rx_scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256d ry_rounded = _mm256_round_pd(ry_scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

                alignas(32) double rx_arr[4], ry_arr[4];
                _mm256_store_pd(rx_arr, rx_rounded);
                _mm256_store_pd(ry_arr, ry_rounded);

                for (int v = 0; v < vec_size; ++v) {
                    int uq = static_cast<int>(rx_arr[v]);
                    int vq = static_cast<int>(ry_arr[v]);
                    bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                    auto& dst = master_hash[quantized_bin];
                    if (dst.empty()) dst.reserve(8);
                    dst.push_back(basis_entry);
                }
            }

            // Handle remainder
            for (int k = aligned_len; k <  MODEL_LEN(m); ++k) {
                if (k == i || k == j) continue;

                const double tx = x_coords[k] - mx;
                const double ty = y_coords[k] - my;

                double rx = tx * cosA - ty * sinA;
                double ry = tx * sinA + ty * cosA;
                rx *= scale_factor;
                ry *= scale_factor;

                int uq = static_cast<int>(std::round(rx * inv_bin_size));
                int vq = static_cast<int>(std::round(ry * inv_bin_size));
                bin_pair quantized_bin = {(double)uq, (double)vq, bin_size};

                auto& dst = master_hash[quantized_bin];
                if (dst.empty()) dst.reserve(8);
                dst.push_back(basis_entry);
            }
        }
    }

    _mm_free(x_coords);
    _mm_free(y_coords);
}



// ================================
// Match scene points against hash table
// ================================

// Returns votes for potential matches
votes match_scene_TRS( std::vector<point>& scene_points, int m, hash_table& htable, double bin_size) {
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

// This version uses the stage 1 optimizations 
votes match_scene_TRS_opt1(std::vector<point>& scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    
    // Stage 1: Strength reduction - precompute division
    const double inv_bin_size = 1.0 / bin_size;
    
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const point& p1 = scene_points[i];
            const point& p2 = scene_points[j];
            
            const double dx = p2.x - p1.x;
            const double dy = p2.y - p1.y;
            const double len = std::sqrt(dx * dx + dy * dy);  
            if (len < 1e-12) continue;  // Early exit
            
            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1.x + p2.x);
            const double my = 0.5 * (p1.y + p2.y);
            const double sf = 2.0 / len;
            
            for (int k = 0; k < m; ++k) {
                if (k == i || k == j) continue;
                
                const point& p = scene_points[k];
                const double tx = p.x - mx;
                const double ty = p.y - my;
                const double rx = tx * cosA - ty * sinA;
                const double ry = tx * sinA + ty * cosA;
                const double rx_scaled = rx * sf;
                const double ry_scaled = ry * sf;
                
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
    return vote_counter;
}
// This version uses the stage 2 optimizations 
votes match_scene_TRS_opt2(std::vector<point>& scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    
    const double inv_bin_size = 1.0 / bin_size;
    const int BLOCK_SIZE = 8;  
    
    // Stage 2: Structure of Arrays for better cache performance
    std::vector<double> x_coords(m);
    std::vector<double> y_coords(m);
    for (int i = 0; i < m; ++i) {
        x_coords[i] = scene_points[i].x;
        y_coords[i] = scene_points[i].y;
    }
    
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const double p1_x = x_coords[i];
            const double p1_y = y_coords[i];
            const double p2_x = x_coords[j];
            const double p2_y = y_coords[j];
            
            const double dx = p2_x - p1_x;
            const double dy = p2_y - p1_y;
            const double len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-12) continue;
            
            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1_x + p2_x);
            const double my = 0.5 * (p1_y + p2_y);
            const double sf = 2.0 / len;
            
            for (int k_start = 0; k_start < m; k_start += BLOCK_SIZE) {
                const int k_end = std::min(k_start + BLOCK_SIZE, m);
                
                for (int k = k_start; k < k_end; k++) {
                    if (k == i || k == j) continue;
                    
                    if (k + 1 < k_end && k + 1 != i && k + 1 != j) {
                        __builtin_prefetch(&x_coords[k + 1], 0, 1);
                        __builtin_prefetch(&y_coords[k + 1], 0, 1);
                    }
                    
                    const double tx = x_coords[k] - mx;
                    const double ty = y_coords[k] - my;
                    const double rx = tx * cosA - ty * sinA;
                    const double ry = tx * sinA + ty * cosA;
                    const double rx_scaled = rx * sf;
                    const double ry_scaled = ry * sf;
                    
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
// This version uses the stage 3 optimizations 
votes match_scene_TRS_opt3(std::vector<point>& scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    
    const double inv_bin_size = 1.0 / bin_size;
    const int BLOCK_SIZE = 8;
    
    alignas(32) std::vector<double> x_coords(m);
    alignas(32) std::vector<double> y_coords(m);
    
    for (int i = 0; i < m; ++i) {
        x_coords[i] = scene_points[i].x;
        y_coords[i] = scene_points[i].y;
    }
    
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const double p1_x = x_coords[i];
            const double p1_y = y_coords[i];
            const double p2_x = x_coords[j];
            const double p2_y = y_coords[j];
            
            const double dx = p2_x - p1_x;
            const double dy = p2_y - p1_y;
            const double len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-12) continue;
            
            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double mx = 0.5 * (p1_x + p2_x);
            const double my = 0.5 * (p1_y + p2_y);
            const double sf = 2.0 / len;
            
            for (int k_start = 0; k_start < m; k_start += BLOCK_SIZE) {
                const int k_end = std::min(k_start + BLOCK_SIZE, m);
                
                for (int k = k_start; k < k_end; k++) {
                    if (k == i || k == j) continue;
                    
                    if (k + 4 < k_end) {
                        __builtin_prefetch(&x_coords[k + 4], 0, 1);
                        __builtin_prefetch(&y_coords[k + 4], 0, 1);
                    }
                    
                    const double tx = x_coords[k] - mx;
                    const double ty = y_coords[k] - my;
                    
                    const double tx_cosA = tx * cosA;
                    const double tx_sinA = tx * sinA;
                    const double ty_cosA = ty * cosA;
                    const double ty_sinA = ty * sinA;
                    
                    const double rx = (tx_cosA - ty_sinA) * sf;
                    const double ry = (tx_sinA + ty_cosA) * sf;
                    
                    const int uq = static_cast<int>(std::round(rx * inv_bin_size));
                    const int vq = static_cast<int>(std::round(ry * inv_bin_size));
                    const bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};
                    
                    const auto it = htable.find(quantized_bin);
                    if (it != htable.end()) {
                        // Stage 3: Cache-friendly vote accumulation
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
//Additionally stage 4 opt, best one with average speedup of 1.5x compared to the original version using our new hash table.
votes match_scene_TRS_opt4(std::vector<point>& scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;
    
    const double inv_bin_size = 1.0 / bin_size;
    const int BLOCK_SIZE = 8;
    const int VECTOR_SIZE = 4;
    
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const point p1 = scene_points[i];
            const point p2 = scene_points[j];
            const double mx = 0.5 * (p1.x + p2.x);
            const double my = 0.5 * (p1.y + p2.y);
            const double dx = p2.x - p1.x;
            const double dy = p2.y - p1.y;
            
            const double len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-12) continue;
            
            const double angle = std::atan2(dy, dx);
            const double cosA = std::cos(-angle);
            const double sinA = std::sin(-angle);
            const double sf = 2.0 / len;
            
            for (int k_start = 0; k_start < m; k_start += BLOCK_SIZE) {
                const int k_end = std::min(k_start + BLOCK_SIZE, m);
                
                int k;
                for (k = k_start; k <= k_end - VECTOR_SIZE; k += VECTOR_SIZE) {
                    alignas(32) double px[VECTOR_SIZE], py[VECTOR_SIZE];
                    bool valid[VECTOR_SIZE];
                    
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
                    
                    const __m256d px_vec = _mm256_load_pd(px);
                    const __m256d py_vec = _mm256_load_pd(py);
                    const __m256d mx_vec = _mm256_set1_pd(mx);
                    const __m256d my_vec = _mm256_set1_pd(my);
                    const __m256d cosA_vec = _mm256_set1_pd(cosA);
                    const __m256d sinA_vec = _mm256_set1_pd(sinA);
                    const __m256d sf_vec = _mm256_set1_pd(sf);
                    const __m256d inv_bin_vec = _mm256_set1_pd(inv_bin_size);
                    
                    const __m256d tx_vec = _mm256_sub_pd(px_vec, mx_vec);
                    const __m256d ty_vec = _mm256_sub_pd(py_vec, my_vec);
                    
                    const __m256d rx_part1 = _mm256_mul_pd(tx_vec, cosA_vec);
                    const __m256d rx_part2 = _mm256_mul_pd(ty_vec, sinA_vec);
                    const __m256d rx_vec = _mm256_sub_pd(rx_part1, rx_part2);
                    
                    const __m256d ry_part1 = _mm256_mul_pd(tx_vec, sinA_vec);
                    const __m256d ry_part2 = _mm256_mul_pd(ty_vec, cosA_vec);
                    const __m256d ry_vec = _mm256_add_pd(ry_part1, ry_part2);
                    
                    const __m256d rx_scaled = _mm256_mul_pd(rx_vec, sf_vec);
                    const __m256d ry_scaled = _mm256_mul_pd(ry_vec, sf_vec);
                    const __m256d rx_quantized = _mm256_mul_pd(rx_scaled, inv_bin_vec);
                    const __m256d ry_quantized = _mm256_mul_pd(ry_scaled, inv_bin_vec);
                    
                    alignas(32) double rx_vals[VECTOR_SIZE], ry_vals[VECTOR_SIZE];
                    _mm256_store_pd(rx_vals, rx_quantized);
                    _mm256_store_pd(ry_vals, ry_quantized);
                    
                    for (int v = 0; v < VECTOR_SIZE; v++) {
                        if (!valid[v]) continue;
                        
                        const int uq = static_cast<int>(std::round(rx_vals[v]));
                        const int vq = static_cast<int>(std::round(ry_vals[v]));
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
                
                for (; k < k_end; k++) {
                    if (k == i || k == j) continue;
                    
                    const point p = scene_points[k];
                    const double tx = p.x - mx;
                    const double ty = p.y - my;
                    const double rx = tx * cosA - ty * sinA;
                    const double ry = tx * sinA + ty * cosA;
                    const double rx_scaled = rx * sf;
                    const double ry_scaled = ry * sf;
                    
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
    MODEL_ALLOC(m,num_points);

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
void process_votes_and_find_winner_opt(const votes& v, const std::map<int, std::string>& category_names) {
    std::map<int, int> model_votes;
    int max_votes = 0;
    int winning_model_id = -1;
    
    for (const auto& vote_entry : v) {
        const int model_id = vote_entry.first.row.model_id;
        const int count = vote_entry.second;
        
        const int new_total = (model_votes[model_id] += count);
        
        if (__builtin_expect(new_total > max_votes, 0)) {
            max_votes = new_total;
            winning_model_id = model_id;
        }
    }
    if (__builtin_expect(winning_model_id != -1, 1)) {
        const auto category_it = category_names.find(winning_model_id);
        if (category_it != category_names.end()) {
            std::cout << "\nFinal winner is Model ID: " << winning_model_id 
                      << " (" << category_it->second << ") with " 
                      << max_votes << " votes" << std::endl;
        }
    }
}


// ================================
// Warmup phase with current optimization and artificial data
// ================================

void warmup_phase(double bin_size) {
    std::cout << "\n=== Warmup Phase Started ===\n";

    const int TOTAL_MODELS = 100;
    const int NUM_TEST_MODELS = 30;
    const int MAX_POINTS_TRAIN = 70;
    const int MAX_POINTS_TEST = 100;
    const int NUM_POINTS_PER_MODEL = 200;

    // Transformation parameters (match main())
    const double tx = 30.0;
    const double ty = -20.0;
    const double center_x = 6.0;
    const double center_y = 6.0;
    const double angle = M_PI / 12.0;  // 15 degrees
    const double scale = 0.5;

    int base_model_id = 9990;
    std::map<int, std::string> local_categories;
    hash_table warmup_hash;
    std::vector<model> all_models;

    // === RNG setup for reproducibility ===
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist_x(0.0, 600.0);
    std::uniform_real_distribution<double> dist_y(0.0, 600.0);

    // === 1. Create all 30 models with random points ===
    for (int i = 0; i < TOTAL_MODELS; ++i) {
        model m;
        m.model_id = base_model_id + i;
        MODEL_ALLOC(m,NUM_POINTS_PER_MODEL)

        for (int p = 0; p < NUM_POINTS_PER_MODEL; ++p) {
            m.points[p].x = dist_x(rng);
            m.points[p].y = dist_y(rng);
        }

        local_categories[m.model_id] = "RandomClass_" + std::to_string(m.model_id);
        all_models.push_back(m);  // Store full original model
    }

    // === 2. Hash the models after reduction ===
    for (const model& m : all_models) {
        model reduced = GET_MAX_POINTS_OPT(m, MAX_POINTS_TRAIN);
        BUILD_TRS_HASH_OPT(reduced, bin_size, warmup_hash);
        MODEL_FREE(reduced);
    }

    // === 3. Test using 10 transformed models ===
    for (int i = 0; i < NUM_TEST_MODELS; ++i) {
        model base = all_models[i];
        model test = GET_MAX_POINTS_OPT(base, MAX_POINTS_TEST);

        TRANSFORM_MODEL_OPT(test, tx, ty, center_x, center_y, angle, scale);

        votes v = MATCH_SCENE_TRS_OPT(test.points, MODEL_LEN(test), warmup_hash, bin_size);

        std::cout << "\n[Warmup Match] Model ID: " << test.model_id
                  << " (" << local_categories[test.model_id] << ")";

        process_votes_and_find_winner(v, local_categories);

        MODEL_FREE(test);
        MODEL_FREE(base);
    }

    // === Cleanup remaining unused models ===
    for (int i = NUM_TEST_MODELS; i < TOTAL_MODELS; ++i) {
        MODEL_FREE(all_models[i]);
    }

    std::cout << "\n=== Warmup Phase Completed ===\n";
}


// ================================
// Main function
// ================================

// Main function implementing offline model building and online matching
int main() {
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
    // Warmup phase
    warmup_phase(bin_size);

    // ===============================================
    // Load annotations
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
    // ===============================

    // Initialize hash table, processed models and image count
    hash_table master_hash;
    std::vector<model> processed_models;

    // First loop - Process points and get max points
    for (auto& [img_file, annots] : annotations.items()) {
        model m = process_annotation(annots);
        m = GET_MAX_POINTS_OPT(m, MAX_POINTS_TRAIN);
        processed_models.push_back(m);
    }

    // ===============================================
    //Build Hash Table (Maximilian) 
    // ===============================================
    std::cout << "\nBuilding hash table" << std::endl;
    for (auto& m : processed_models) {
        BUILD_TRS_HASH_OPT(m, bin_size, master_hash);
        MODEL_FREE(m);
    }

    std::cout << "\nHash table built" << std::endl;


    // ================================
    // Online model matching
    // ================================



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
        test_model = GET_MAX_POINTS_OPT(test_model, MAX_POINTS_TEST);

        // Visualize the points in the model
        //visualize_model(test_model,width,height,"test_model");

        // Apply all transformations to the test model
        
        TRANSFORM_MODEL_OPT(test_model, tx, ty, center_x, center_y, angle, scale);

        // Visualize the points in the model
        //visualize_model(test_model,width,height,"test_model_after_transform");

        votes v = MATCH_SCENE_TRS_OPT(test_model.points, MODEL_LEN(test_model), master_hash, bin_size);

        // Call function to process votes and find winner
        process_votes_and_find_winner(v, category_names);
        
        //print  model id
        std::cout << "Ground truth Model ID: " << model_id << std::endl;

        // Clean up
        MODEL_FREE(test_model);
        count++;

    }
    return 0;
}
 