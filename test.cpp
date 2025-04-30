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
    int model_id;    // Unique identifier for the object category
    int view_id;     // Identifier for specific view/annotation
    point* points;   // Array of feature points
    int len;         // Number of points
} model;

// Structure for transformed coordinates and bin size
typedef struct {
    double rx;       
    double ry;       
    double bin_size; 
} bin_pair;

// Structure for point pair indices
typedef struct {
    int i;           
    int j;           
} indices;

// Structure for hash table row entry
typedef struct {
    int model_id;    
    indices basis;   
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
// Visualization
// ================================

void visualize_points(const cv::Mat& img, const model& m) {
    // Create a copy of image for display
    cv::Mat display_img;
    if (img.channels() == 1) {
        cv::cvtColor(img, display_img, cv::COLOR_GRAY2BGR);
    } else {
        display_img = img.clone();
    }

    // Draw red circles at each feature point
    for (int i = 0; i < m.len; ++i) {
        cv::Point center(m.points[i].x, m.points[i].y);
        cv::circle(display_img, center, 2, cv::Scalar(0, 0, 255), -1);
    }

    // Display and wait for user input
    cv::imshow("Image with Points", display_img);
    cv::waitKey(0);  
    cv::destroyWindow("Image with Points");
}

// ================================
// Feature extraction
// ================================

// Extract feature points using SIFT detector within segmentation mask
// This approach finds distinctive points based on image gradients
model extract_features_from_segmentation_sift(const std::vector<std::vector<double>>& segmentation, const std::string& image_path, int object_id, int annotation_id, int max_points,bool visualize ) {
    model result;
    result.model_id = object_id;
    result.view_id = annotation_id;
    result.points = nullptr;
    result.len = 0;

    // Load image and check validity
    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) return result;

    // Create binary mask from segmentation polygon
    cv::Mat mask = cv::Mat::zeros(img.rows, img.cols, CV_8UC1);
    for (const auto& poly : segmentation) {
        std::vector<cv::Point> contour;
        for (size_t i = 0; i + 1 < poly.size(); i += 2) {
            contour.emplace_back(cv::Point(static_cast<int>(poly[i]), static_cast<int>(poly[i+1])));
        }
        std::vector<std::vector<cv::Point>> contours = {contour};
        cv::fillPoly(mask, contours, cv::Scalar(255));
    }

    // Detect SIFT features within mask
    std::vector<cv::KeyPoint> keypoints;
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(max_points * 2);
    sift->detect(img, keypoints, mask);

    // Alternative ORB detector (commented out)
    // std::vector<cv::KeyPoint> keypoints;
    // cv::Ptr<cv::ORB> orb = cv::ORB::create(max_points * 2);
    // orb->detect(img, keypoints, mask);

    // Sort by response strength and limit number of points
    std::sort(keypoints.begin(), keypoints.end(), [](const auto& a, const auto& b) { return a.response > b.response; });
    if (keypoints.size() > max_points) keypoints.resize(max_points);

    // Convert keypoints to model points
    result.len = keypoints.size();
    result.points = new point[result.len];
    for (int i = 0; i < result.len; ++i) {
        result.points[i] = { keypoints[i].pt.x, keypoints[i].pt.y };
    }
    if (visualize)
        visualize_points(img, result);
    return result;
}

// Extract feature points by sampling along object boundary
// This approach gives more uniform point distribution along the shape contour
model extract_features_from_segmentation_sampling_along_perimeter(const std::vector<std::vector<double>>& segmentation,const std::string& image_path,int object_id,int annotation_id,int max_points,bool visualize) {
    model result;
    result.model_id = object_id;
    result.view_id = annotation_id;
    result.points = nullptr;
    result.len = 0;

    std::vector<cv::Point2f> all_points;
    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) return result;

    // Extract all polygon vertices
    for (const auto& poly : segmentation) {
        for (size_t i = 0; i + 1 < poly.size(); i += 2) {
            all_points.emplace_back(poly[i], poly[i + 1]);
        }
    }

    if (all_points.size() < 2) {
        return result; // Not enough points to sample
    }

    // Calculate total perimeter length
    double total_length = 0.0;
    for (size_t i = 0; i < all_points.size() - 1; ++i) {
        total_length += cv::norm(all_points[i+1] - all_points[i]);
    }
    total_length += cv::norm(all_points.back() - all_points[0]); // Close the loop

    if (total_length < 1e-3) return result; // Skip very small objects

    // Calculate spacing between samples
    int num_samples = std::min(max_points, (int)all_points.size());
    double spacing = total_length / num_samples;

    // Sample points evenly along perimeter
    std::vector<point> sampled_points;
    double accumulated = 0.0;
    size_t idx = 0;

    cv::Point2f p1 = all_points[0];
    size_t next_idx = 1;

    while ((int)sampled_points.size() < num_samples) {
        cv::Point2f p2 = all_points[next_idx % all_points.size()];
        double seg_len = cv::norm(p2 - p1);

        if (accumulated + seg_len >= spacing) {
            // Interpolate new point
            double ratio = (spacing - accumulated) / seg_len;
            cv::Point2f new_pt = p1 + ratio * (p2 - p1);
            sampled_points.push_back({new_pt.x, new_pt.y});
            accumulated = 0.0;
            p1 = new_pt;
        } else {
            accumulated += seg_len;
            p1 = p2;
            ++next_idx;
        }
    }

    // Store sampled points in result
    result.len = sampled_points.size();
    result.points = new point[result.len];
    for (int i = 0; i < result.len; ++i) {
        result.points[i] = sampled_points[i];
    }

    if (visualize)
        visualize_points(img, result);

    return result;
}

// ================================
// Transform point coordinates relative to basis points
// ================================

// This creates pose-invariant coordinates for geometric hashing
bin_pair transform(point p1, point p2, point p) {
    double dx = p2.x - p1.x, dy = p2.y - p1.y;
    double len = hypot(dx, dy);
    if (len < 1e-12) return {0, 0, -1.0};  // Invalid basis
    // Create unit vector for new coordinate system
    double ux = dx / len, uy = dy / len;
    // Transform point relative to basis
    double px = p.x - p1.x, py = p.y - p1.y;
    double rx = (px * ux + py * uy);        // x coordinate in new system
    double ry = (-px * uy + py * ux);       // y coordinate in new system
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
int visualize_matches(point* model_pts,
    int    n_model,
    point* scene_pts,
    int    n_scene,
    votes& vote_counter,
    double MATCH_THRESH = 0.2)
{

if (vote_counter.empty()) {
std::cout << "No votes — no match found.\n";
return 0;
}
auto best_it = vote_counter.begin();
int best_count = best_it->second;
for (auto it = vote_counter.begin(); it != vote_counter.end(); ++it) {
if (it->second > best_count) {
best_count = it->second;
best_it = it;
}
}
const vote_index& best = best_it->first;
std::cout << "Best match: model_id=" << best.row.model_id
<< ", model_basis=(" << best.row.basis.i << "," << best.row.basis.j << ")"
<< ", scene_basis=(" << best.ij.i << "," << best.ij.j << ")"
<< " with votes=" << best_count << "\n";

int mb1 = best.row.basis.i, mb2 = best.row.basis.j;
int sb1 = best.ij.i,     sb2 = best.ij.j;
std::complex<double> M1(model_pts[mb1].x, model_pts[mb1].y),
       M2(model_pts[mb2].x, model_pts[mb2].y),
       S1(scene_pts[sb1].x, scene_pts[sb1].y),
       S2(scene_pts[sb2].x, scene_pts[sb2].y);
std::complex<double> M_centroid = (M1 + M2) / 2.0;
std::complex<double> S_centroid = (S1 + S2) / 2.0;
std::complex<double> A = (S2 - S1) / (M2 - M1);

std::vector<point> transformed_model;
transformed_model.reserve(n_model);

for (int k = 0; k < n_model; ++k) {
std::complex<double> Mk(model_pts[k].x, model_pts[k].y);
std::complex<double> Sk = S_centroid + A * (Mk - M_centroid);
transformed_model.push_back({Sk.real(), Sk.imag()});
}

int matched_count = 0;
for (int i = 0; i < n_scene; ++i) {
bool is_matched = false;
double sx = scene_pts[i].x, sy = scene_pts[i].y;

for (auto &mp : transformed_model) {
double d = std::hypot(sx - mp.x, sy - mp.y);
if (d < MATCH_THRESH) {
is_matched = true;
break;
}
}
std::cout << " Scene Pt[" << i << "] = (" << sx << "," << sy << "): "
<< (is_matched ? "MATCHED\n" : "unmatched\n");
if (is_matched) ++matched_count;
}

return matched_count;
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
    std::string base_dir = "data/";
    std::string image_dir = base_dir + "images/";
    std::string annot_path = base_dir + "annotations.json";

    //Test image path
    std::string test_img_folder_path = "data/test/";
    std::string test_img_name = "000000347630.jpg";
    std::string test_img_path = test_img_folder_path + test_img_name;

    //Hash path
    std::string hash_path = "master_hash.yml";

    // ================================
    // Parameters
    // ================================
    //Bin size
    double bin_size = 0.08;

    //Max points
    const int MAX_POINTS_Offline = 40;
    const int MAX_POINTS_Online = 300;

    // Load annotations
    std::ifstream annot_file(annot_path);
    json annotations;
    annot_file >> annotations;

    // Build category name lookup
    std::map<int, std::string> category_names;
    for (auto& [img_file, annots] : annotations.items()) {
        int model_id = annots[0]["category_id"];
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
        const int MAX_IMAGES = 150;

        for (auto& [img_file, annots] : annotations.items()) {
            if (image_count >= MAX_IMAGES) break;

            std::string img_path = image_dir + img_file;
            if (!fs::exists(img_path)) continue;

            auto& first_annot = annots[0];
            int model_id = first_annot["category_id"];
            int annotation_id = first_annot["id"];
            auto segmentation = first_annot["segmentation"].get<std::vector<std::vector<double>>>();

            // Extract features and add to hash table
            model m = extract_features_from_segmentation_sampling_along_perimeter(
                segmentation, img_path, model_id, annotation_id, MAX_POINTS_Offline, false);
            hash_table small = build_TRS_hash(m, bin_size);
            for (auto& [key, val] : small)
                master_hash[key].insert(master_hash[key].end(), val.begin(), val.end());
            delete[] m.points;

            image_count++;
            std::cout << "Processed image " << image_count << " of " << MAX_IMAGES << std::endl;
        }
        save_hash_to_file(master_hash, hash_path);
        std::cout << "Saved hash to " << hash_path << std::endl;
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
        hash_table htable = load_hash_from_file(hash_path);

        auto test_annot = annotations[test_img_name][0];
        auto test_segmentation = test_annot["segmentation"].get<std::vector<std::vector<double>>>();
        int test_model_id = test_annot["category_id"];
        int test_annot_id = test_annot["id"];

        // Extract features and match
        model test_model = extract_features_from_segmentation_sampling_along_perimeter(
            test_segmentation, test_img_path, test_model_id, test_annot_id, MAX_POINTS_Online, true);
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
