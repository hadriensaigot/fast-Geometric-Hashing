#include <unordered_map>
#include <map>
#include <complex.h>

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

typedef std::unordered_map<bin_pair, hrow*> hash_table;
// default value necessary? getter/setter perhaps?
typedef std::map<vote_index, int> votes;

bin_pair transform(point p1, point p2, point p) {

}

hash_table build_TRS_hash(model &model, double bin_size){

}

votes match_scene_TRS(point *scene_points, hash_table htable, double bin_size){

 }


int highlight_matches(point *model_pts, point *scene_pts, votes v){

}

int main(){ 

}