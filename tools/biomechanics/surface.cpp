// Independent check on the displayed skin. This code has no access to the IK
// constraints. It skins the GLB vertices and looks for triangle crossings.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

namespace {
struct P {
    double x, y, z;
    P operator+(P b) const { return {x + b.x, y + b.y, z + b.z}; }
    P operator-(P b) const { return {x - b.x, y - b.y, z - b.z}; }
    P operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(P b) const { return x * b.x + y * b.y + z * b.z; }
    P cross(P b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
    double get(int n) const { return n == 0 ? x : n == 1 ? y : z; }
};
struct Transform {
    P p, x, y, z;
    P apply(P v) const { return p + x * v.x + y * v.y + z * v.z; }
};
struct Box {
    P lo{1e7, 1e7, 1e7}, hi{-1e7, -1e7, -1e7};
    void add(P v) {
        lo = {min(lo.x, v.x), min(lo.y, v.y), min(lo.z, v.z)};
        hi = {max(hi.x, v.x), max(hi.y, v.y), max(hi.z, v.z)};
    }
    void add(const Box &b) {
        add(b.lo);
        add(b.hi);
    }
    bool touches(const Box &b) const {
        return hi.x >= b.lo.x && hi.y >= b.lo.y && hi.z >= b.lo.z && b.hi.x >= lo.x && b.hi.y >= lo.y &&
               b.hi.z >= lo.z;
    }
    int axis() const {
        P d = hi - lo;
        return d.x > d.y ? (d.x > d.z ? 0 : 2) : (d.y > d.z ? 1 : 2);
    }
};
struct Face {
    int a, b, c, zone;
};
struct Tri {
    P a, b, c;
    bool pierce(P x, P y) const {
        P edge1 = b - a, edge2 = c - a, dir = y - x;
        P h = dir.cross(edge2);
        double det = edge1.dot(h);
        if (fabs(det) < 1e-10)
            return false;
        P s = x - a;
        double u = s.dot(h) / det;
        if (u < 0 || u > 1)
            return false;
        P q = s.cross(edge1);
        double v = dir.dot(q) / det;
        if (v < 0 || v + u > 1)
            return false;
        double t = edge2.dot(q) / det;
        return t > 1e-9 && t < 1 - 1e-9;
    }
    bool cuts(const Tri &q) const { return pierce(q.a, q.b) || pierce(q.b, q.c) || pierce(q.c, q.a); }
};
struct Node {
    int left = -1, right = -1, lo = 0, hi = 0;
    bool leaf() const { return left < 0; }
};
struct Skin {
    vector<P> points;
    vector<Box> bounds;
    const vector<Node> &nodes;
    const vector<Face> &faces;
    Skin(int n, const vector<Node> &tree, const vector<Face> &f)
        : points(n), bounds(tree.size()), nodes(tree), faces(f) {}
    Tri get(int i) const {
        auto f = faces[i];
        return {points[f.a], points[f.b], points[f.c]};
    }
    // Refit a hierarchy in bind-space order. All vertices are evaluated
    // using the same four weights and bind offsets as the GLB.
    Box fit(int i) {
        const auto &t = nodes[i];
        Box box;
        if (!t.leaf()) {
            box.add(fit(t.left));
            box.add(fit(t.right));
        } else {
            for (int j = t.lo; j < t.hi; j++) {
                auto f = faces[j];
                box.add(points[f.a]);
                box.add(points[f.b]);
                box.add(points[f.c]);
            }
        }
        return bounds[i] = box;
    }
    bool intersects(int a, int b, const Skin &other) const {
        if (!bounds[a].touches(other.bounds[b]))
            return false;
        const auto &x = nodes[a];
        const auto &y = nodes[b];
        if (x.leaf() && y.leaf()) {
            for (int i = x.lo; i < x.hi; i++)
                for (int j = y.lo; j < y.hi; j++) {
                    Tri p = get(i), q = other.get(j);
                    if (p.cuts(q) || q.cuts(p))
                        return true;
                }
            return false;
        }
        if (y.leaf() || (!x.leaf() && x.hi - x.lo >= y.hi - y.lo))
            return intersects(x.left, b, other) || intersects(x.right, b, other);
        return intersects(a, y.left, other) || intersects(a, y.right, other);
    }
};
struct Tree {
    vector<Node> nodes;
    vector<Face> faces;
    const P *bind;
    int root[6];
    int build(int lo, int hi) {
        int idx = nodes.size();
        nodes.emplace_back();
        nodes[idx].lo = lo;
        nodes[idx].hi = hi;
        if (hi - lo > 8) {
            Box box;
            for (int i = lo; i < hi; i++) {
                auto f = faces[i];
                box.add(bind[f.a]);
                box.add(bind[f.b]);
                box.add(bind[f.c]);
            }
            int axis = box.axis(), m = lo + (hi - lo) / 2;
            auto center = [&](Face f) { return (bind[f.a] + bind[f.b] + bind[f.c]).get(axis); };
            nth_element(faces.begin() + lo, faces.begin() + m, faces.begin() + hi,
                        [&](Face a, Face b) { return center(a) < center(b); });
            int left = build(lo, m), right = build(m, hi);
            nodes[idx].left = left;
            nodes[idx].right = right;
        }
        return idx;
    }
    Tree(const P *p, int n, const Face *f) : bind(p) {
        for (int g = 0; g < 6; g++) {
            int lo = faces.size();
            for (int i = 0; i < n; i++)
                if (f[i].zone == g)
                    faces.push_back(f[i]);
            root[g] = build(lo, faces.size());
        }
    }
};
} // namespace
extern "C" void check(int nv, int nf, int count, const P *pos, const Face *faces, const int *id,
                      const double *wt, const P *origin, const Transform *rig, double *report) {
    Tree t(pos, nf, faces);
    Skin sk[2] = {{nv, t.nodes, t.faces}, {nv, t.nodes, t.faces}};
    vector<P> local(nv * 4);
    for (int i = 0; i < nv; i++)
        for (int j = 4 * i; j < 4 * i + 4; j++)
            local[j] = pos[i] - origin[id[j]];
    for (int k = 0; k < count; k++) {
        double *out = report + 13 * k;
        out[0] = 0;
        for (int h = 0; h < 2; h++) {
            auto &s = sk[h];
            const auto *joint = rig + (2 * k + h) * 22;
            for (int i = 0; i < nv; i++) {
                P p{};
                for (int j = i * 4; j < i * 4 + 4 && wt[j]; j++)
                    p = p + joint[id[j]].apply(local[j]) * wt[j];
                if (!h)
                    p.x *= -1;
                s.points[i] = p;
            }
            for (int i = 0; i < 6; i++)
                out[1 + h * 6 + i] = s.fit(t.root[i]).lo.z;
        }
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < i; j++) {
                if (i / 6 == j / 6 && j % 6 == 0)
                    continue;
                if (sk[i / 6].intersects(t.root[i % 6], t.root[j % 6], sk[j / 6])) {
                    out[0] = (i + 1) * 100 + j + 1;
                    break;
                }
            }
    }
}
