#include <unordered_map>
#include <map>
#include <complex.h>

typedef struct {
    double rx;
    double ry;
    double bin_size;
} bin_pair;

typedef struct {
    double x;
    double y;
} point;

bin_pair transform(point p1, point p2, point p);  // your custom transform


#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <fstream>
#include <regex>
#include <iostream>
#include <string>

// Add these two lines for JSON support
#include <nlohmann/json.hpp>
using json = nlohmann::json;

// Constants
const int MAX_POINTS = 500;

typedef struct {
    int model_id;
    point *points;
    int len;
} model;



typedef struct {
    int i;
    int j;
} indices;

typedef struct {
    int model_id;
    indices basis;

} hrow;

typedef struct {
    hrow row;
    indices ij;

} vote_index;

//to have bin_pair as keys in hashtable must do this : 
bool operator==(const bin_pair& a, const bin_pair& b) {
    return (int)a.rx == (int)b.rx && (int)a.ry == (int)b.ry;
}

namespace std {
    template<>
    struct hash<bin_pair> {
        std::size_t operator()(const bin_pair& bp) const {
            return hash<int>()((int)bp.rx) ^ (hash<int>()((int)bp.ry) << 1);
        }
    };
}

//to have hrow as keys in votes must do this : 
bool operator<(const hrow& a, const hrow& b) {
    if (a.model_id != b.model_id) return a.model_id < b.model_id;
    if (a.basis.i != b.basis.i) return a.basis.i < b.basis.i;
    return a.basis.j < b.basis.j;
}

<<<<<<< HEAD
//typedef std::unordered_map<bin_pair, hrow*> hash_table;
typedef std::unordered_map<bin_pair, std::vector<hrow>> hash_table;
// default value necessary? getter/setter perhaps?
typedef std::map<hrow, int> votes;

=======
typedef std::unordered_map<bin_pair, hrow*> hash_table;
// default value necessary? getter/setter perhaps?
typedef std::map<hrow, int> votes;
>>>>>>> origin/main


void visualize_points(const cv::Mat& img, const model& m) {
    // Prepare image for display
    cv::Mat display_img;
    if (img.channels() == 1) {
        cv::cvtColor(img, display_img, cv::COLOR_GRAY2BGR);
    } else {
        display_img = img.clone();
    }

    // Draw red circles at each point
    for (int i = 0; i < m.len; ++i) {
        cv::Point center(m.points[i].x, m.points[i].y);
        cv::circle(display_img, center, 1, cv::Scalar(0, 0, 255), -1);
    }

    cv::imshow("Image with Points", display_img);
    cv::waitKey(0);  // Wait for any key
    cv::destroyWindow("Image with Points");
}

model extract_features_from_bbox(const std::vector<double>& bbox, const std::string& image_path, int object_id) {
    model result;
    result.model_id = object_id;
    result.points = nullptr;
    result.len = 0;

    // Load image in color
    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to load image: " << image_path << std::endl;
        return result;
    }

    // Parse and validate bounding box
    if (bbox.size() != 4) {
        std::cerr << "Invalid bounding box size." << std::endl;
        return result;
    }

    int x = static_cast<int>(bbox[0]);
    int y = static_cast<int>(bbox[1]);
    int w = static_cast<int>(bbox[2]);
    int h = static_cast<int>(bbox[3]);

    if (w <= 0 || h <= 0 || x < 0 || y < 0 || x + w > img.cols || y + h > img.rows) {
        std::cerr << "Invalid or out-of-bounds bounding box." << std::endl;
        return result;
    }

    cv::Rect roi(x, y, w, h);

    // Create a mask limited to the bounding box
    cv::Mat mask = cv::Mat::zeros(img.size(), CV_8UC1);
    mask(roi).setTo(255);

    // Detect keypoints using SIFT with mask
    std::vector<cv::KeyPoint> keypoints;
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(MAX_POINTS * 2);
    sift->detect(img, keypoints, mask);

    // Sort by response strength and keep top MAX_POINTS
    std::sort(keypoints.begin(), keypoints.end(), 
              [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
                  return a.response > b.response;
              });
    if ((int)keypoints.size() > MAX_POINTS) {
        keypoints.resize(MAX_POINTS);
    }

    // Allocate and copy keypoints to result
    result.len = static_cast<int>(keypoints.size());
    result.points = new point[result.len];
    for (int i = 0; i < result.len; ++i) {
        result.points[i].x = keypoints[i].pt.x;
        result.points[i].y = keypoints[i].pt.y;
    }

    // Visualize result
    visualize_points(img, result);
    return result;
}

model extract_features_from_bbox_2(const std::vector<double>& bbox, const std::string& image_path, int object_id) {
    model result;
    result.model_id = object_id;
    result.points = nullptr;
    result.len = 0;

    // Load the input image
    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to load image: " << image_path << std::endl;
        return result;
    }

    // Parse and validate bounding box
    if (bbox.size() != 4) {
        std::cerr << "Invalid bounding box size." << std::endl;
        return result;
    }

    int x = static_cast<int>(bbox[0]);
    int y = static_cast<int>(bbox[1]);
    int w = static_cast<int>(bbox[2]);
    int h = static_cast<int>(bbox[3]);

    if (w <= 0 || h <= 0 || x < 0 || y < 0 || x + w > img.cols || y + h > img.rows) {
        std::cerr << "Invalid or out-of-bounds bounding box." << std::endl;
        return result;
    }

    cv::Rect roi(x, y, w, h);

    // Create a mask limited to the ROI
    cv::Mat mask = cv::Mat::zeros(img.size(), CV_8UC1);
    mask(roi).setTo(255);

    // ---- SIFT detection ----
    std::vector<cv::KeyPoint> sift_kp;
    cv::Mat sift_desc;
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(MAX_POINTS * 3);
    sift->detectAndCompute(img, mask, sift_kp, sift_desc);

    // ---- ORB detection ----
    std::vector<cv::KeyPoint> orb_kp;
    cv::Mat orb_desc;
    cv::Ptr<cv::ORB> orb = cv::ORB::create(MAX_POINTS * 3);
    orb->detectAndCompute(img, mask, orb_kp, orb_desc);

    // ---- Merge by spatial proximity ----
    const float match_radius = 3.0f;
    std::vector<cv::KeyPoint> merged_kp;
    for (const auto& kp1 : sift_kp) {
        for (const auto& kp2 : orb_kp) {
            if (cv::norm(kp1.pt - kp2.pt) < match_radius) {
                merged_kp.push_back(kp1);  // Optionally average kp1.pt and kp2.pt
                break;
            }
        }
    }

    // Sort by response
    std::sort(merged_kp.begin(), merged_kp.end(),
              [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
                  return a.response > b.response;
              });

    if ((int)merged_kp.size() > MAX_POINTS) {
        merged_kp.resize(MAX_POINTS);
    }

    // Store final points in model
    result.len = merged_kp.size();
    result.points = new point[result.len];
    for (int i = 0; i < result.len; ++i) {
        result.points[i].x = merged_kp[i].pt.x;
        result.points[i].y = merged_kp[i].pt.y;
    }

    // Visualize points
    //visualize_points(img, result);

    return result;
}

bool extract_scene_points(const std::string& scene_annotations_path,
                          const std::string& image_base_dir,
                          point* scene_points, int& scene_points_size) {
    scene_points_size = 0;

    // Open scene annotations JSON
    std::ifstream annot_file_scene(scene_annotations_path);
    if (!annot_file_scene.is_open()) {
        std::cerr << "Could not open scene annotations file: " << scene_annotations_path << std::endl;
        return false;
    }

    json annotations_scene;
    annot_file_scene >> annotations_scene;
    annot_file_scene.close();

    // Process first scene (you can extend if needed)
    for (auto it = annotations_scene.begin(); it != annotations_scene.end(); ++it) {
        std::string image_file = it.key();
        std::string image_path = image_base_dir + image_file;

        // Extract bbox and category_id
        std::vector<double> bbox = it.value()[0]["bbox"];
        int object_id = it.value()[0]["category_id"];

        // Run feature extraction
        model scene_model = extract_features_from_bbox_2(bbox, image_path, object_id);

        if (scene_model.points != nullptr) {
            scene_points_size = std::min(scene_model.len, MAX_POINTS);
            for (int i = 0; i < scene_points_size; ++i) {
                scene_points[i] = scene_model.points[i];
            }
            delete[] scene_model.points;
            return true; // Successfully loaded points
        } else {
            std::cerr << "No points extracted for scene: " << image_file << std::endl;
            return false;
        }
    }

    std::cerr << "No scene entries found in JSON." << std::endl;
    return false;
}


void build_TRS_hash(const model& m, double bin_size, hash_table& htable){

    for (int i = 0; i < m.len; ++i) {
        for (int j = 0; j < m.len; ++j) {
            if (i == j) continue;

            point p1 = m.points[i];
            point p2 = m.points[j];

            double dist = hypot(p2.x - p1.x, p2.y - p1.y);
            if (dist < 1e-12) continue;

            for (int k = 0; k < m.len; ++k) {
                if (k == i || k == j) continue;

                bin_pair binned = transform(p1, p2, m.points[k]);
                if (binned.bin_size < 0) continue;

                int uq = static_cast<int>(round(binned.rx / bin_size));
                int vq = static_cast<int>(round(binned.ry / bin_size));

                bin_pair quantized_bin = {
                    static_cast<double>(uq),
                    static_cast<double>(vq),
                    bin_size
                };

                // Store a value directly (no heap allocation!)
                hrow hr = {m.model_id, {i, j}};

                // Append to the bin’s vector
                htable[quantized_bin].push_back(hr);
            }
        }
    }
    
    
}


bin_pair transform(point p1, point p2, point p) {
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double len = hypot(dx, dy);

    bin_pair result;
    if (len < 1e-12) {
        result.rx = result.ry = 0;
        result.bin_size = -1.0;
        return result;
    }

    double ux = dx / len;
    double uy = dy / len;
    double px = p.x - p1.x;
    double py = p.y - p1.y;

    result.rx = (px * ux + py * uy);
    result.ry = (-px * uy + py * ux);
    result.bin_size = len;

    return result;
}

votes match_scene_TRS(point* scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (i == j) continue;

            double dist = hypot(scene_points[j].x - scene_points[i].x,
                                scene_points[j].y - scene_points[i].y);
            if (dist < 1e-12) continue; // skip degenerate basis

            for (int k = 0; k < m; ++k) {
                if (k == i || k == j) continue;

                bin_pair binned = transform(scene_points[i], scene_points[j], scene_points[k]);
                if (binned.bin_size < 0) continue; // invalid transform

                int uq = static_cast<int>(round(binned.rx / bin_size));
                int vq = static_cast<int>(round(binned.ry / bin_size));

                bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};

                auto it = htable.find(quantized_bin);
                if (it != htable.end()) {
                    for (const hrow& hr : it->second) {
                        vote_counter[hr] += 1;
                    }
                }

            }
        }}
    
    return vote_counter;
}
<<<<<<< HEAD
 
=======

// assuming your structs and typedefs already declared as you wrote

bin_pair transform(point p1, point p2, point p) {
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double len = hypot(dx, dy);

    bin_pair result;
    if (len < 1e-12) {
        result.rx = result.ry = 0;
        result.bin_size = -1.0;
        return result;
    }

    double ux = dx / len;
    double uy = dy / len;
    double px = p.x - p1.x;
    double py = p.y - p1.y;

    result.rx = (px * ux + py * uy);
    result.ry = (-px * uy + py * ux);
    result.bin_size = len;

    return result;
}

votes match_scene_TRS(point* scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (i == j) continue;

            double dist = hypot(scene_points[j].x - scene_points[i].x,
                                scene_points[j].y - scene_points[i].y);
            if (dist < 1e-12) continue; // skip degenerate basis

            for (int k = 0; k < m; ++k) {
                if (k == i || k == j) continue;

                bin_pair binned = transform(scene_points[i], scene_points[j], scene_points[k]);
                if (binned.bin_size < 0) continue; // invalid transform

                int uq = static_cast<int>(round(binned.rx / bin_size));
                int vq = static_cast<int>(round(binned.ry / bin_size));

                bin_pair quantized_bin = {static_cast<double>(uq), static_cast<double>(vq), bin_size};

                auto it = htable.find(quantized_bin);
                if (it != htable.end() && it->second != nullptr) {
                    hrow* hr = it->second;
                    vote_counter[*hr] += 1;
                }
            }
        }
    }

    return vote_counter;
}


>>>>>>> origin/main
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


hash_table load_hash_table(const std::string& path, double bin_size) {
    hash_table htable;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Failed to read hash table from " << path << std::endl;
        return htable;
    }

    json j;
    in >> j;
    in.close();

    for (const auto& entry : j) {
        bin_pair bin = {
            static_cast<double>(entry["rx"].get<int>()),
            static_cast<double>(entry["ry"].get<int>()),
            bin_size
        };

        hrow hr;
        hr.model_id = entry["model_id"].get<int>();
        hr.basis.i = entry["basis_i"].get<int>();
        hr.basis.j = entry["basis_j"].get<int>();

        htable[bin].push_back(hr);
    }

    return htable;
}

void save_hash_table(const hash_table& htable, const std::string& path) {
    json j;

    for (const auto& entry : htable) {
        const bin_pair& bin = entry.first;
        for (const hrow& hr : entry.second) {
            json row;
            row["rx"] = (int)bin.rx;
            row["ry"] = (int)bin.ry;
            row["model_id"] = hr.model_id;
            row["basis_i"] = hr.basis.i;
            row["basis_j"] = hr.basis.j;
            j.push_back(row);
        }
    }

    std::ofstream out(path);
    if (!out) {
        std::cerr << "Failed to write hash table to " << path << std::endl;
        return;
    }

    out << j.dump(2);  // pretty print
    out.close();
}




// ====== Main =======
// --- Unified main() --
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./main <mode> (0=build, 1=match)\n";
        return 1;
    }

    int mode = std::stoi(argv[1]);

    std::string base_dir = "data/";
    std::string image_dir = base_dir + "images/";
    std::string annot_models_path = base_dir + "annotations_model.json";
    std::string annot_scene_path  = base_dir + "annotations_scene.json";
    std::string hash_table_path   = base_dir + "hash_table.json";

    double bin_size = 0.01;
    

    if (mode == 0) {
        hash_table global_hash;
        // Mode 0: construire le hash table et le sauvegarder
        std::ifstream annot_file(annot_models_path);
        if (!annot_file.is_open()) {
            std::cerr << "Could not open " << annot_models_path << "\n";
            return 1;
        }

        json annotations;
        annot_file >> annotations;
        annot_file.close();

       
       

        for (auto it = annotations.begin(); it != annotations.end(); ++it) {
            std::string image_file = it.key();
            std::string image_path = image_dir + image_file;

            std::vector<double> bbox = it.value()[0]["bbox"];
            int model_id = it.value()[0]["category_id"];

            model m = extract_features_from_bbox_2(bbox, image_path, model_id);
            build_TRS_hash(m, bin_size, global_hash);
            delete[] m.points;
            } 
            save_hash_table(global_hash, hash_table_path);
            std::cout << "Hash table saved to " << hash_table_path << "\n";          
        }

    else if(mode == 1) {
        // Mode 1: charger et matcher contre une scène

        point scene_points[MAX_POINTS];
        int scene_points_size = 0;

        if (!extract_scene_points(annot_scene_path, image_dir, scene_points, scene_points_size)) {
            std::cerr << "Scene extraction failed. Exiting.\n";
            return 1;
        }

        std::cout << "Scene loaded: " << scene_points_size << " points.\n";

        hash_table htable = load_hash_table(hash_table_path, bin_size);
        std::cout << "Hash table loaded. Matching...\n";

        votes vote_result = match_scene_TRS(scene_points, scene_points_size, htable, bin_size);

        int max_votes = 0;
        hrow best_match;
        bool found_match = false;

        for (const auto& v : vote_result) {
            if (v.second > max_votes) {
                max_votes = v.second;
                best_match = v.first;
                found_match = true;
            }
        }

        if (found_match) {
            std::cout << "Scene matched with model " << best_match.model_id
                      << " using basis (" << best_match.basis.i << ", " << best_match.basis.j << ")"
                      << " with " << max_votes << " votes.\n";
        } else {
            std::cout << "No match found.\n";
        }
    } else {
        std::cerr << "Invalid mode: " << mode << "\n";
    }

    return 0;
}