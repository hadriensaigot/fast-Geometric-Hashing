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


point mirror_x(const point& p) {
    return {p.x, -p.y};
}

point mirror_y(const point& p) {
    return {-p.x, p.y};
}

point mirror_xy(const point& p) {
    return {-p.x, -p.y};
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

void transform_model(model& m, double tx = 0.0, double ty = 0.0,double center_x = 0.0, double center_y = 0.0, double angle_rad = 0.0, double scaling = 1.0, bool flip_x = false, bool flip_y = false) {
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

        // Mirror
        if (flip_x && flip_y)      p = mirror_xy(p);
        else if (flip_x)           p = mirror_x(p);
        else if (flip_y)           p = mirror_y(p);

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

// Save hash table to file for persistence
void save_hash_to_file(const hash_table& htable, const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    fs << "hash" << "[";
    for (const auto& kv : htable) {
        for (const auto& hr : kv.second) {
            fs << "{" << "rx" << (int)kv.first.rx << "ry" << (int)kv.first.ry 
               << "model_id" << hr->model_id << "i" << hr->basis.i << "j" << hr->basis.j << "}";
        }
    }
    fs << "]";
    fs.release();
}

void save_hash_to_file_binary(const hash_table& htable, const std::string& path) {
    std::ofstream ofs(path);
    boost::archive::text_oarchive oa(ofs);
    oa << htable;
}

// Load hash table from file
hash_table load_hash_from_file(const std::string& path) {
    hash_table htable;
    cv::FileStorage fs(path, cv::FileStorage::READ);
    cv::FileNode n = fs["hash"];
    for (auto it = n.begin(); it != n.end(); ++it) {
        int rx, ry, model_id, i, j;
        (*it)["rx"] >> rx; (*it)["ry"] >> ry;
        (*it)["model_id"] >> model_id; (*it)["i"] >> i; (*it)["j"] >> j;
        bin_pair bp = {(double)rx, (double)ry, 0.001};
        hrow* row = new hrow{model_id, {i, j}};
        htable[bp].push_back(row);
    }
    fs.release();
    return htable;
}

hash_table load_hash_from_file_binary(const std::string& path) {
    std::ifstream ifs(path);
    boost::archive::text_iarchive ia(ifs);
    hash_table htable;
    ia >> htable;
    return htable;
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

    // ================================
    // Paths
    // ================================
    
    //Base directory
    std::string base_dir = "data_artificical/";
    std::string image_dir = base_dir + "images/";
    std::string annot_path = base_dir + "200_annotations.json";

    //Test image path
    //std::string test_img_name = "000000033625.jpg"; //Model ID: 581737 (elephant)
    //std::string test_img_name = "000000034170.jpg"; // Model ID: 599304 (giraffe)
    std::string test_img_name = "000000090820.jpg"; // Model ID: 156815 (airplane)
    std::string test_img_path = image_dir + test_img_name;

    //Hash path
    std::string hash_path = "master_hash.yml";
    std::string hash_path_binary = "master_hash";

    // ================================
    // Parameters
    // ================================
    //Bin size
    double bin_size = 0.0001;

    //Max points
    const int MAX_POINTS_TRAIN=30;
    const int MAX_POINTS_TEST=100;

    //===============================================
    // Transformation parameters
    //===============================================

    // Define transformation parameters:
    // Translation: Move model by tx units right, ty units down
    double tx = 30.0;
    double ty = -20.0;

    // Center point for rotation
    double center_x = 0.0;  // Center of image width
    double center_y = 0.0; // Center of image height

    // Rotation: Rotate by 45 degrees (π/4 radians) clockwise
    //double angle = 0.0;  // No rotation
    //double angle = M_PI / 36.0;  // 5 degree rotation (pi/36 radians)
    //double angle = M_PI / 18.0;  // 10 degree rotation (pi/18 radians)
    //double angle = M_PI / 12.0;  // 15 degree rotation (pi/12 radians)
    //double angle = M_PI / 9.0;   // 20 degree rotation (pi/9 radians)
    //double angle = M_PI / 7.2;   // 25 degree rotation (pi/7.2 radians)
    double angle = M_PI / 6.0;   // 30 degree rotation (pi/6 radians)
    //double angle = M_PI / 5.14;  // 35 degree rotation (pi/5.14 radians)
    //double angle = M_PI / 4.5;   // 40 degree rotation (pi/4.5 radians)
    //double angle = M_PI / 4.0;   // 45 degree rotation (pi/4 radians)
    //double angle = M_PI / 3.6;   // 50 degree rotation (pi/3.6 radians)

    // Scale: Make model scale_x wider and scale_y taller
    double scale=0.5;

    // Mirroring: Flip over Y-axis only
    bool flip_x = false;  // No flip over X-axis
    bool flip_y = false;   // Yes flip over Y-axis



    // Load annotations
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
        // Build hash table from training images
        hash_table master_hash;

        // Count images processed
        int image_count = 0;

        for (auto& [img_file, annots] : annotations.items()) {
            
            //TODO: Remove this as now annotations are cleaned and should only contain annotations of images that exist
            //std::string img_path = image_dir + img_file;
            //if (!fs::exists(img_path)) continue;

            auto& first_annot = annots[0];
            int model_id = first_annot["id"];
            auto segmentation = first_annot["segmentation"].get<std::vector<std::vector<double>>>();

            // Assume only one polygon (first element)
            const std::vector<double>& coords = segmentation[0];
            int num_points = coords.size() / 2;

            model m;
            m.model_id = model_id;
            m.len = num_points;
            m.points = new point[num_points];

            for (int i = 0; i < num_points; ++i) {
                m.points[i] = {coords[2 * i], coords[2 * i + 1]};
            }

            // Add a function that takes a model and returns a model with MAX_POINTS points
            m = get_max_points(m, MAX_POINTS_TRAIN);


            hash_table small = build_TRS_hash(m, bin_size);
            for (auto& [key, val] : small)
                master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
            delete[] m.points;

            image_count++;
            std::cout << "Processed image " << image_count << std::endl;
        }
        save_hash_to_file(master_hash, hash_path);
        save_hash_to_file_binary(master_hash, hash_path_binary);
        std::cout << "Saved hash to " << hash_path << std::endl;
        std::cout << "Saved binary hash to " << hash_path_binary << std::endl;
    }

    // ================================
    // Online model matching
    // ================================

    else if (mode == "online") {
        // Load hash table and match test image
        if (!fs::exists(hash_path)) {
            std::cerr << "Hash file not found." << std::endl;
            return 1;
        }
        hash_table htable = load_hash_from_file_binary(hash_path_binary);


        // Parse annotation data
        auto test_annot = annotations[test_img_name][0];
        auto test_segmentation = test_annot["segmentation"].get<std::vector<std::vector<double>>>();
        int test_model_id = test_annot["category_id"];
        int test_annot_id = test_annot["id"];

        int width = test_annot["width"];
        int height = test_annot["height"];

        // Flatten coordinates (assuming one polygon only)
        const std::vector<double>& coords = test_segmentation[0];

        // Allocate points
        int num_points = coords.size() / 2;
        model test_model;
        test_model.model_id = test_model_id;
        test_model.len = num_points;
        test_model.points = new point[num_points];

        for (int i = 0; i < num_points; ++i) {
            test_model.points[i] = {coords[2 * i], coords[2 * i + 1]};
        }


        // Add a function that takes a model and returns a model with MAX_POINTS points
        test_model = get_max_points(test_model, MAX_POINTS_TEST);

        // Visualize the points in the model
        visualize_model(test_model,width,height,"test_model");


        // Apply all transformations to the test model
        transform_model(test_model, tx, ty, center_x, center_y, angle, scale, flip_x, flip_y);

        // Visualize the points in the model
        visualize_model(test_model,width,height,"test_model_after_transform");

        votes v = match_scene_TRS(test_model.points, test_model.len, htable, bin_size);

        // Count votes per model and find winner
        std::map<int, int> model_votes;
        for (auto& [vi, count] : v) {
            model_votes[vi.row.model_id] += count;
        }

        // ================================
        // Print results and find winner
        // ================================
        int max_votes = 0;
        int winning_model_id = -1;
        for (auto& [model_id, total_votes] : model_votes) {
            std::string category = category_names[model_id];
            std::cout << "Model ID: " << model_id << " (" << category << ") - Total votes: " << total_votes << std::endl;
            if (total_votes > max_votes) {
                max_votes = total_votes;
                winning_model_id = model_id;
            }
        }


        if (winning_model_id != -1) {
            std::cout << "\nFinal winner is Model ID: " << winning_model_id 
                      << " (" << category_names[winning_model_id] << ") with " 
                      << max_votes << " votes" << std::endl;
        }
    }
    return 0;
}
