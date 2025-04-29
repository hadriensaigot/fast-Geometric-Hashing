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

typedef struct {
    int model_id;
    point *points;
    int len;
} model;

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

hash_table build_TRS_hash(model &model, double bin_size){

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


int visualize_matches(const point* model_pts,
    int    n_model,
    const point* scene_pts,
    int    n_scene,
    const votes& vote_counter,
    double MATCH_THRESH = 0.2)
{
//find best key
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

// 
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

int visualize_matches_2_easier(const point* , int ,
    const point* , int n_scene,
    const votes& vote_counter,
    double MATCH_THRESH = 0.2)
{
if (vote_counter.empty()) {
std::cout << "No match found.\n";
return 0;
}

auto best_it = std::max_element(
vote_counter.begin(), vote_counter.end(),
[](auto &a, auto &b){ return a.second < b.second; });
int best_count = best_it->second;

std::cout << "Best votes = " << best_count
<< " out of possible “n choose 2” pairs\n";
std::cout << "Total matched scene points = " << best_count
<< " / " << n_scene << "\n";

return best_count;
}


int main() {
    // Define scene points
    point scene_points[3] = {
        {0, 0}, {1, 0}, {0, 1}
    };

    int m = 3; // Number of scene points
    double bin_size = 1.0;

    // Create a simple hash table manually
    hash_table htable;

    bin_pair bin_key = {0, 1, bin_size};
    hrow* entry = new hrow{1, {0,1}};
    htable[bin_key] = entry;

    // Now call match_scene_TRS
    votes v = match_scene_TRS(scene_points, m, htable, bin_size);

    for (const auto& entry : v) {
        const vote_index& vi = entry.first;
        int count = entry.second;
        std::cout << "Model " << vi.row.model_id
                  << ", Model Basis (" << vi.row.basis.i << "," << vi.row.basis.j << ")"
                  << ", Scene Basis (" << vi.ij.i << "," << vi.ij.j << ")"
                  << ", Votes: " << count << std::endl;
    }

   
    delete entry;

    return 0;


}