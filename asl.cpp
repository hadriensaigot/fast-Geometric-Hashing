#include <iostream>
#include <unordered_map>
#include <map>
#include <cmath> // for hypot, round

// ---------------- Struct Definitions ----------------

typedef struct {
    double x;
    double y;
} point;

typedef struct {
    int i;
    int j;
} indices;

typedef struct {
    int model_id;
    indices basis;
} hrow;

typedef struct {
    double rx;
    double ry;
    double bin_size;
} bin_pair;

typedef struct {
    hrow row;
    indices ij;
} vote_index;

// -------------- Operator overloads -------------------

// operator< for vote_index (for std::map)
bool operator<(const vote_index& a, const vote_index& b) {
    if (a.row.model_id != b.row.model_id) return a.row.model_id < b.row.model_id;
    if (a.row.basis.i != b.row.basis.i) return a.row.basis.i < b.row.basis.i;
    if (a.row.basis.j != b.row.basis.j) return a.row.basis.j < b.row.basis.j;
    if (a.ij.i != b.ij.i) return a.ij.i < b.ij.i;
    return a.ij.j < b.ij.j;
}

// operator== and hash for bin_pair (for unordered_map)
bool operator==(const bin_pair& a, const bin_pair& b) {
    return (int)a.rx == (int)b.rx && (int)a.ry == (int)b.ry;
}

namespace std {
    template<>
    struct hash<bin_pair> {
        size_t operator()(const bin_pair& bp) const {
            return hash<int>()((int)bp.rx) ^ (hash<int>()((int)bp.ry) << 1);
        }
    };
}

// ------------------ Typedefs -------------------------
typedef std::unordered_map<bin_pair, hrow*> hash_table;
typedef std::map<vote_index, int> votes;

// ------------------ Functions ------------------------

// Transform a point into a basis (p1, p2)
bin_pair transform(point p1, point p2, point p) {
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double len = hypot(dx, dy);
    if (len < 1e-12) {
        return {0, 0, -1.0};
    }
    double ux = dx / len;
    double uy = dy / len;
    double px = p.x - p1.x;
    double py = p.y - p1.y;
    double rx = (px * ux + py * uy);
    double ry = (-px * uy + py * ux);
    return {rx, ry, len};
}

// Matching scene to models
votes match_scene_TRS(point* scene_points, int m, hash_table& htable, double bin_size) {
    votes vote_counter;

    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            double dd = hypot(scene_points[j].x - scene_points[i].x,
                              scene_points[j].y - scene_points[i].y);
            if (dd < 1e-12) {
                continue;
            }
            for (int k = 0; k < m; ++k) {
                if (k == i || k == j) continue;

                bin_pair binned = transform(scene_points[i], scene_points[j], scene_points[k]);
                if (binned.bin_size < 0) {
                    continue;
                }
                int uq = static_cast<int>(round(binned.rx / bin_size));
                int vq = static_cast<int>(round(binned.ry / bin_size));

                bin_pair quantized_bin = { (double)uq, (double)vq, bin_size };

                auto it = htable.find(quantized_bin);
                if (it != htable.end() && it->second != nullptr) {
                    hrow* hr = it->second;

                    vote_index vi;
                    vi.row.model_id = hr->model_id;
                    vi.row.basis = hr->basis;
                    vi.ij = {i, j};

                    vote_counter[vi] += 1;
                }
            }
        }
    }

    return vote_counter;
}

// ------------------ Main Test ------------------------

int main() {
    // Define scene points
    point scene_points[3] = {
        {0, 0}, {1, 0}, {0, 1}
    };

    int m = 3; // Number of scene points
    double bin_size = 1.0;

    // Create a simple hash table manually
    hash_table htable;

    // Pretend during preprocessing, we found:
    // basis (scene point 0, 1), third point at (0,1) → (0,1) after transform
    bin_pair bin_key = {0, 1, bin_size}; // quantized bin
    hrow* entry = new hrow{1, {0,1}}; // model_id = 1, basis (0,1)
    htable[bin_key] = entry;

    // Now call match_scene_TRS
    votes v = match_scene_TRS(scene_points, m, htable, bin_size);

    // Print the resulting votes
    for (const auto& entry : v) {
        const vote_index& vi = entry.first;
        int count = entry.second;
        std::cout << "Model " << vi.row.model_id
                  << ", Model Basis (" << vi.row.basis.i << "," << vi.row.basis.j << ")"
                  << ", Scene Basis (" << vi.ij.i << "," << vi.ij.j << ")"
                  << ", Votes: " << count << std::endl;
    }

    // Clean up heap memory
    delete entry;

    return 0;
}
