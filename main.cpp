#include <unordered_map>
#include <map>
#include <complex.h>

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
    double x;
    double y;
} point;

typedef struct {
    int model_id;
    point *points;
    int len;
} model;

typedef struct {
    double rx;
    double ry;
    double bin_size;
} bin_pair;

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

typedef std::unordered_map<bin_pair, hrow*> hash_table;
// default value necessary? getter/setter perhaps?
typedef std::map<hrow, int> votes;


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
    visualize_points(img, result);

    return result;
}


bin_pair transform(point p1, point p2, point p) {

}

hash_table build_TRS_hash(model &model, double bin_size){

}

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


int highlight_matches(point *model_pts, point *scene_pts, votes v){

}



// ====== Main =======
int main() {

    // Paths to the data andd annotations
    std::string base_dir = "data/";
    std::string image_dir = base_dir + "images/";
    std::string annot_path = base_dir + "annotations.json";

    // Load the annotations
    std::ifstream annot_file(annot_path);
    if (!annot_file.is_open()) {
        std::cout << "Could not open annotations file" << std::endl;
        return 1;
    }

    // Parse the annotations
    json annotations;
    annot_file >> annotations;
    annot_file.close();

    // Iterate over the annotations
    for (auto it = annotations.begin(); it != annotations.end(); ++it) {
        std::string image_file = it.key();
        std::string image_path = image_dir + image_file;

        // Check if image exists before processing
        std::ifstream image_check(image_path);
        if (!image_check.good()) {
            //std::cout << "Skipping missing image: " << image_file << std::endl;
            image_check.close();
            continue;
        }
        image_check.close();

        // Get the bounding box and model id
        std::vector<double> bbox = it.value()[0]["bbox"];
        int model_id = it.value()[0]["category_id"];

        // Extract features from the bounding box
        model m = extract_features_from_bbox_2(bbox, image_path, model_id);

        // Delete the points array
        delete[] m.points;
    }

    return 0;
}