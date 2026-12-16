// PhiraMind tabletop actuator. All positions are millimetres, angles are
// radians, time is in seconds. This freestanding module has no clock, files,
// random number generator or network. One instance belongs to one player.
#include <math.h>
#include <stdint.h>

#define API(name) extern "C" __attribute__((export_name(#name)))
namespace {
constexpr double pi = 3.14159265358979323846, rad = pi / 180;
double lo(double a, double b) {
    return a < b ? a : b;
}
double hi(double a, double b) {
    return a > b ? a : b;
}
double bound(double x, double lower, double upper) {
    return lo(upper, hi(lower, x));
}
double unit(double x) {
    return bound(x, 0, 1);
}
double smooth(double x) {
    x = unit(x);
    return x * x * (3 - 2 * x);
}
double sq(double v) {
    return v * v;
}

struct V {
    double x, y, z;
    V operator+(V v) const { return {x + v.x, y + v.y, z + v.z}; }
    V operator-(V v) const { return {x - v.x, y - v.y, z - v.z}; }
    V operator*(double a) const { return {x * a, y * a, z * a}; }
    double dot(V q) const { return x * q.x + y * q.y + z * q.z; }
    double norm2() const { return dot(*this); }
    double length() const { return sqrt(norm2()); }
    V limit(double d) const { return norm2() > d * d ? *this * (d / length()) : *this; }
    V world(int sign) const { return {x * sign, y, z}; }
};

struct Basis {
    V x, y, z;
    V apply(V q) const { return x * q.x + y * q.y + z * q.z; }
    V inverse(V q) const { return {q.dot(x), q.dot(y), q.dot(z)}; }
    Basis operator*(const Basis &b) const { return {apply(b.x), apply(b.y), apply(b.z)}; }
};
Basis zxy(double yaw, double pitch, double roll) {
    // Rz(yaw) * Ry(roll) * Rx(pitch).
    double c = cos(yaw), s = sin(yaw), u = cos(pitch), v = sin(pitch), h = cos(roll), k = sin(roll);
    return {{c * h, s * h, -k},
            {c * k * v - s * u, s * k * v + c * u, h * v},
            {c * k * u + s * v, s * k * u - c * v, h * u}};
}
struct Node {
    V p;
    Basis axes;
};
struct Chain {
    double side, knuckle, pip, dip;
};
struct Anatomy {
    V root;
    double a, b, c, r, away, inward;
};
constexpr Anatomy digit[4] = {{{-24.1, -1.3, .2}, 36, 22.7, 15.6, 5.55, 22, 13},
                              {{-7.1, 1.6, .8}, 39.8, 25.9, 16.3, 5.8, 13, 13},
                              {{9.2, -1, 0}, 37.3, 24.3, 15.8, 5.35, 14, 15},
                              {{23.8, -8, -2.5}, 30, 17, 13.4, 4.86, 14, 25}};
constexpr V thumb[4] = {{-18, -54, -4}, {-37.5, -32, -10}, {-43, -8, -13}, {-43, 11, -13}};
constexpr V rest[4] = {{-31, 50, 0}, {-9, 57, 0}, {12, 50, 0}, {32, 34, 0}};
constexpr double coupling[4] = {.61, .63, .62, .58};
constexpr double lift[4] = {8.6, 9.4, 10.2, 11.2};
constexpr double minPalmGap = 93.5;
constexpr double hSpeed = 550, zSpeed = 140, yawSpeed = 3.1, airSpeed = 1075, padSpeed = 755;
constexpr double minPip = 6 * rad, maxPip = 96 * rad;
constexpr double maxSpreadRate = 11, maxMcpRate = 15, maxPipRate = 18, maxDipRate = 13;

struct Palm {
    V p;
    double yaw;
};
struct Pose {
    Palm palm[2];
    V pad[8];
};
struct Rig {
    Node hand[2][22];
    Chain angles[8];
};
struct Goal {
    double mode, x, y, eta, confidence;
};
enum { REST = 0, AIM = 1, PLANT = 2, SLIDE = 3, RELEASE = 4, INTENT = 5 };
struct Margin {
    double gap;
    int first, second, parts;
};
struct Control {
    Pose pose;
    Goal target[8];
    Rig rig;
    double metrics[16];
};
static_assert(sizeof(Node) == 12 * 8 && sizeof(Pose) == 32 * 8 && sizeof(Goal) == 5 * 8);
Control io;
Pose velocity, prior;
double width = 210, last_dt = 1.0 / 60, since[8], lifted[8];
int blocked, frames;
int flip(int h) {
    return h ? 1 : -1;
}
Basis palm_basis(Palm p) {
    return zxy(p.yaw, .132 + (p.p.z - 39) * .008, .055);
}
double length(int i) {
    const Anatomy &d = digit[i];
    return d.a + d.b + d.c;
}
double reach2(int i, double pip) {
    const auto &d = digit[i];
    double dip = pip * coupling[i];
    return sq(d.a) + sq(d.b) + sq(d.c) +
           2 * (d.a * d.b * cos(pip) + d.b * d.c * cos(dip) + d.a * d.c * cos(pip + dip));
}
// Increasing the bend strictly reduces reach on this interval. The table
// locates a short bracket and one Newton update gives submicron residuals.
constexpr int N = 256;
double table[4][N + 1];
void lookup() {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j <= N; j++)
            table[i][j] = reach2(i, minPip + (maxPip - minPip) * j / N);
}
double bend(int i, double d2) {
    int l = 0, h = N;
    while (l + 1 < h) {
        int k = (l + h) / 2;
        if (table[i][k] > d2)
            l = k;
        else
            h = k;
    }
    double t = unit((table[i][l] - d2) / (table[i][l] - table[i][h]));
    double a = minPip + (maxPip - minPip) * (l + t) / N;
    if (d2 > table[i][0] || d2 < table[i][N])
        return a;
    const auto &d = digit[i];
    double c = coupling[i];
    double derivative =
        -2 * (d.a * d.b * sin(a) + d.b * d.c * c * sin(c * a) + d.a * d.c * (1 + c) * sin((1 + c) * a));
    return a + (d2 - reach2(i, a)) / derivative;
}
int forward(const Pose &pose, Rig &rig) {
    int failed = 0;
    for (int h = 0; h < 2; h++) {
        const int sign = flip(h);
        Node *hand = rig.hand[h];
        const Palm &p = pose.palm[h];
        Basis b = palm_basis(p);
        V base = p.p.world(sign);
        V wrist = base + b.apply({0, -68, 0});
        hand[0] = {wrist, b};
        double arm = bound(.265 + (83 - wrist.x) * .0024, .095, .41);
        hand[1] = {wrist, zxy(bound(arm, p.yaw - .40, p.yaw + .40), -.115, .054)};
        // Thumbs rest below the first web, slightly flexed towards the index.
        // They never issue a touchscreen command in this tabletop profile.
        V q = base + b.apply(thumb[0]);
        double span = pose.palm[1].p.x - pose.palm[0].p.x;
        double tuck = smooth((135 + 12 * p.yaw - span) / 45);
        for (int k = 0; k < 3; k++) {
            constexpr double ab[3] = {.088, .166, -.038}, fl[3] = {-.061, -.088, -.043};
            constexpr double adduction[3] = {.185, .262, .29};
            Basis ax = b * zxy(ab[k] - tuck * adduction[k], fl[k] - .042 * tuck, -.14 - .11 * k);
            hand[18 + k] = {q, ax};
            q = q + ax.apply(thumb[k + 1] - thumb[k]);
        }
        hand[21] = {q, hand[20].axes};
        for (int j = 0; j < 4; j++) {
            int f = h + 2 * j, k = 2 + 4 * j;
            const Anatomy &d = digit[j];
            V root = base + b.apply(d.root);
            V target = pose.pad[f].world(sign);
            V ray = b.inverse(target - root);
            double rho = sqrt(sq(ray.x) + sq(ray.y));
            double splay = atan2(ray.x, ray.y);
            double norm2 = ray.norm2();
            double beta = bend(j, norm2), gamma = coupling[j] * beta;
            double alpha = atan2(d.b * sin(beta) + d.c * sin(beta + gamma),
                                 d.a + d.b * cos(beta) + d.c * cos(beta + gamma));
            double mcp = atan2(-ray.z, rho) - alpha;
            rig.angles[f] = {splay, mcp, beta, gamma};
            if (!(norm2 <= table[j][0] + 1e-6 && norm2 >= table[j][N] - 1e-6 &&
                  splay >= -rad * d.away && splay <= rad * d.inward && mcp >= -21 * rad &&
                  mcp <= 73 * rad && target.z >= d.r - .0001))
                failed |= 1 << f;
            Basis heading = b * zxy(-splay, 0, 0);
            double flex[3] = {mcp, mcp + beta, mcp + beta + gamma}, sizes[3] = {d.a, d.b, d.c};
            V point = root;
            for (int n = 0; n < 3; n++) {
                double a = cos(flex[n]), u = sin(flex[n]);
                Basis rot = {heading.x, heading.y * a - heading.z * u, heading.y * u + heading.z * a};
                hand[k + n] = {point, rot};
                point = point + rot.y * sizes[n];
            }
            hand[k + 3] = {point, hand[k + 2].axes};
            if (hand[k + 1].p.z < 8.15 || hand[k + 2].p.z < 7.25 || hand[k + 2].axes.y.z > -.135)
                failed |= 1 << f;
        }
    }
    return failed;
}

// Closest points on two complete segments, including parallel segments,
// ends and oblique crossings. Unlike a joint-only test this sees collisions
// halfway down a phalanx.
struct Bone {
    V a, b;
    double r;
};
double segment2(const Bone &e, const Bone &f) {
    V u = e.b - e.a, v = f.b - f.a, w = e.a - f.a;
    double a = u.norm2(), b = u.dot(v), c = v.norm2(), d = u.dot(w), q = v.dot(w);
    double det = a * c - b * b;
    double x = det > 1e-9 ? unit((b * q - d * c) / det) : 0;
    double y = (b * x + q) / c;
    if (y < 0) {
        y = 0;
        x = unit(-d / a);
    } else if (y > 1) {
        y = 1;
        x = unit((b - d) / a);
    }
    return (w + u * x - v * y).norm2();
}
struct Digit {
    Bone bone[3];
    double left, right;
    int n;
};
Digit anatomy(const Rig &r, int f) {
    int h = f % 2, j = f / 2, k = 2 + j * 4;
    int sign = flip(h);
    Digit out{};
    out.left = 500;
    out.right = -500;
    // The first web is one continuous skin surface. Start the independent
    // capsules just beyond the web, then cover every segment to the pad.
    for (int n = 0; n < 3; n++) {
        V a = r.hand[h][k + n].p.world(sign), b = r.hand[h][k + n + 1].p.world(sign);
        if (n == 0 && j < 4)
            a = a + (b - a) * .29;
        constexpr double radius[3] = {7.82, 7.46, 6.55};
        constexpr double thumbRadius[3] = {11.55, 10.22, 7.86};
        double size = j < 4 ? (radius[n] * digit[j].r / 5.55 + .20) : thumbRadius[n];
        out.bone[out.n++] = {a, b, size};
        out.left = lo(out.left, lo(a.x, b.x) - size);
        out.right = hi(out.right, hi(a.x, b.x) + size);
    }
    return out;
}
int clearance(const Rig &rig, Margin *report = nullptr) {
    int mask = 0;
    Digit body[10];
    if (report)
        *report = {1e4, -1, -1, -1};
    for (int i = 0; i < 10; i++) {
        body[i] = anatomy(rig, i);
        if (i >= 8 && rig.hand[i % 2][21].p.z < 7.35)
            mask |= 1 << (i % 2);
        for (int j = 0; j < i; j++) {
            const Digit &a = body[i], &b = body[j];
            if (!report && (a.left > b.right + .09 || b.left > a.right + .09))
                continue;
            for (int k = 0; k < a.n; k++)
                for (int m = 0; m < b.n; m++) {
                    const Bone &u = a.bone[k], &v = b.bone[m];
                    double d = segment2(u, v), total = u.r + v.r;
                    if (report && d < sq(total + report->gap)) {
                        double gap = sqrt(d) - total;
                        if (gap < report->gap)
                            *report = {gap, i, j, 10 * k + m};
                    }
                    if (d < sq(total + .09))
                        mask |= (1 << (i < 8 ? i : i % 2)) | (1 << (j < 8 ? j : j % 2));
                }
        }
    }
    return mask;
}
// When both hands rotate outward their thenar pads approach one another
// even with wide knuckle separation. Reserve space at the thumb bases too.
double palmGap(const Pose &pose) {
    double twist = fabs(pose.palm[0].yaw - pose.palm[1].yaw);
    return hi(minPalmGap, 100.0 - 32 * (pose.palm[0].yaw + pose.palm[1].yaw)) + 8 * twist;
}
int valid(const Pose &pose, Rig &r) {
    int failed = forward(pose, r);
    if (pose.palm[1].p.x - pose.palm[0].p.x < palmGap(pose))
        failed |= 255;
    for (int h = 0; h < 2; h++) {
        const Palm &p = pose.palm[h];
        if (p.p.z < 36 || p.p.z > 44 || p.yaw < -.245 || p.yaw > .57)
            failed |= h ? 170 : 85;
        auto heading = palm_basis(p).x;
        for (int f = h; f < 6; f += 2) {
            V diff = (pose.pad[f + 2] - pose.pad[f]).world(flip(h));
            if (diff.dot(heading) < 10.8)
                failed |= (5 << f);
            // Adjacent digits do not hinge independently to arbitrary extremes.
            double couplingLimit = (f >= 2 && f < 4 ? 41 : 51) * rad;
            if (fabs(r.angles[f].pip - r.angles[f + 2].pip) > couplingLimit)
                failed |= (5 << f);
        }
    }
    for (int i = 0; i < 8; i += 2)
        for (int j = 1; j < 8; j += 2)
            if (pose.pad[j].x - pose.pad[i].x < 10.5)
                failed |= (1 << i) | (1 << j);
    return failed | clearance(r);
}
V neutral(const Palm &p, int f, double z) {
    int i = f / 2, sign = flip(f % 2);
    V offset = palm_basis(p).apply(rest[i]).world(sign);
    return {p.p.x + offset.x, p.p.y + offset.y, z};
}
Palm home(int h) {
    return {{flip(h) * (width * .108 + 36), -.119 * width - 46, 39.7}, .19};
}
void reset(double w) {
    width = bound(w, 110, 360);
    io = {};
    prior = {};
    velocity = {};
    frames = blocked = 0;
    lookup();
    for (int h = 0; h < 2; h++) {
        Palm p = io.pose.palm[h] = home(h);
        for (int f = h; f < 8; f += 2) {
            io.pose.pad[f] = neutral(p, f, digit[f / 2].r + lift[f / 2]);
            since[f] = 1;
            lifted[f] = lift[f / 2];
        }
    }
    prior = io.pose;
    forward(io.pose, io.rig);
}
Pose mix(const Pose &x, const Pose &y, double t) {
    Pose p;
    for (int h = 0; h < 2; h++) {
        p.palm[h].p = x.palm[h].p + (y.palm[h].p - x.palm[h].p) * t;
        p.palm[h].yaw = x.palm[h].yaw + (y.palm[h].yaw - x.palm[h].yaw) * t;
    }
    for (int f = 0; f < 8; f++)
        p.pad[f] = x.pad[f] + (y.pad[f] - x.pad[f]) * t;
    return p;
}
void audit() {
    Rig &r = io.rig;
    int bad = valid(io.pose, r);
    Margin a;
    clearance(r, &a);
    double *m = io.metrics;
    m[0] = bad;
    m[1] = a.gap;
    m[2] = a.first;
    m[3] = a.second;
    m[4] = a.parts;
    m[5] = blocked;
    m[6] = frames;
    double err = 0;
    for (int f = 0; f < 8; f++) {
        V tip = r.hand[f % 2][5 + 4 * (f / 2)].p.world(flip(f % 2));
        err = hi(err, (io.pose.pad[f] - tip).length());
    }
    m[7] = err;
}
} // namespace

API(address) uint32_t address() {
    return (uint32_t)(uintptr_t)&io;
}
API(begin) int begin(double w) {
    reset(w);
    audit();
    return (int)io.metrics[0];
}
API(inspect) int inspect() {
    audit();
    return (int)io.metrics[0];
}
API(decode) int decode() {
    return forward(io.pose, io.rig);
}

namespace {
bool held(int f) {
    return io.target[f].mode == PLANT || io.target[f].mode == RELEASE;
}
bool on_screen(int f) {
    return held(f) || io.target[f].mode == SLIDE;
}
double weight(int f) {
    Goal &g = io.target[f];
    if (g.mode == REST)
        return 0;
    if (on_screen(f))
        return 1.25;
    if (g.mode == INTENT)
        return 1.2;
    return bound(g.confidence, .08, 1) * (.041 + .959 * smooth((0.28 - g.eta) / 0.201));
}
void part_palms(Pose &pose, double left, double right) {
    double correction = hi(0, palmGap(pose) + 1.8 - pose.palm[1].p.x + pose.palm[0].p.x);
    pose.palm[0].p.x -= correction * left / (left + right);
    pose.palm[1].p.x += correction * right / (left + right);
}
// Place both hands jointly. A pressed pad is immobile. An unassigned pad
// yields sooner than one making a timed approach. These soft projections
// find comfortable targets. The full joint and capsule tests run afterwards.
void project(Pose &p, const double *mobility, int passes, double arm) {
    V sideways[2], along[2], root[8];
    double palmMob[2] = {arm, arm};
    for (int h = 0; h < 2; h++) {
        Palm &a = p.palm[h];
        int sign = flip(h);
        double c = cos(a.yaw), s = sin(a.yaw);
        sideways[h] = {sign * c, s, 0};
        along[h] = {-sign * s, c, 0};
        Basis b = palm_basis(a);
        for (int f = h; f < 8; f += 2) {
            root[f] = b.apply(digit[f / 2].root).world(sign);
            if (held(f))
                palmMob[h] *= .70;
        }
    }
    for (int it = 0; it < passes; it++) {
        part_palms(p, palmMob[0], palmMob[1]);
        for (int i = 0; i < 8; i++) {
            int f = it % 2 ? 7 - i : i, h = f % 2, j = f / 2;
            Palm &a = p.palm[h];
            V rel = p.pad[f] - a.p - root[f];
            double u = rel.dot(sideways[h]), v = rel.dot(along[h]);
            double len = length(j), dz = rel.z;
            double y = bound(v, .435 * len, .914 * len);
            double x = u;
            for (int k = 0; k < 2; k++) {
                double depth = hi(9, y * .98 + dz * .163 - 1.1);
                x = bound(u, -depth * tan(rad * (digit[j].away - 2.1)) + 1.3,
                          depth * tan(rad * (digit[j].inward - 2.1)) - 1.15);
                double m = lo(.96 * len, sqrt(hi(100, sq(.965 * len) - sq(x) - sq(dz))));
                double low = hi(.412 * len, sqrt(hi(0, sq(.699 * len) - sq(x) - sq(dz))));
                y = bound(v, lo(low, m), m);
            }
            V fix = sideways[h] * (x - u) + along[h] * (y - v);
            double part = mobility[f] / (mobility[f] + palmMob[h]);
            p.pad[f] = p.pad[f] + fix * part;
            a.p = a.p - fix * (1 - part);
        }
        for (int h = 0; h < 2; h++)
            for (int n = 0; n < 3; n++) {
                int a = (it % 2 ? 2 - n : n) * 2 + h, b = a + 2;
                double sum = mobility[a] + mobility[b];
                if (!sum)
                    continue;
                V d = p.pad[b] - p.pad[a];
                constexpr double minGap[3] = {16.85, 16.32, 15.35};
                double want = minGap[a / 2];
                const V da = p.pad[a] - p.palm[h].p - root[a], db = p.pad[b] - p.palm[h].p - root[b];
                const double va = hi(12, da.dot(along[h]) + .14 * da.z),
                             vb = hi(12, db.dot(along[h]) + .14 * db.z);
                // A close-packed pair needs room at its first two knuckles as
                // well as at the tip. Keep a small, progressively opening fan.
                double slope = da.dot(sideways[h]) / va - db.dot(sideways[h]) / vb;
                double open = (slope + (a >= 4 ? .09 : .037)) * lo(va, vb);
                double over = hi(want - d.dot(sideways[h]), open);
                if (over > 0) {
                    V correct = sideways[h] * (over / sum);
                    p.pad[a] = p.pad[a] - correct * mobility[a];
                    p.pad[b] = p.pad[b] + correct * mobility[b];
                }
            }
        // Contacts in different hands cannot swap sides on the glass.
        for (int a = 0; a < 8; a += 2)
            for (int b = 1; b < 8; b += 2) {
                double over = 16.65 + p.pad[a].x - p.pad[b].x;
                double sum = mobility[a] + mobility[b];
                if (over > 0 && sum > 0) {
                    p.pad[a].x -= over * mobility[a] / sum;
                    p.pad[b].x += over * mobility[b] / sum;
                }
            }
    }
}
void want(Pose &out, double *m) {
    out = io.pose;
    double yielding[2];
    for (int h = 0; h < 2; h++) {
        const int sign = flip(h);
        Palm a = home(h);
        double turn = a.yaw, activity = 0;
        V center = a.p;
        for (int pass = 0; pass < 2; pass++) {
            double x = a.p.x * .075, y = a.p.y * .075, w = .075;
            double cross = 0, dot = 0;
            Basis rot = zxy(turn, .132, .055);
            for (int f = h; f < 8; f += 2) {
                const Goal &g = io.target[f];
                double mass = weight(f);
                if (mass == 0)
                    continue;
                V offset = rot.apply(rest[f / 2]).world(sign);
                x += mass * (g.x - offset.x);
                y += mass * (g.y - offset.y);
                w += mass;
                for (int i = h; i < f; i += 2) {
                    const Goal &u = io.target[i];
                    V delta = rest[f / 2] - rest[i / 2];
                    double dx = sign * (g.x - u.x), dy = g.y - u.y, k = mass * weight(i);
                    cross += k * (delta.x * dy - delta.y * dx);
                    dot += k * (delta.x * dx + delta.y * dy);
                }
            }
            activity = unit(w - .075);
            center.x = x / w;
            center.y = y / w;
            double neutralYaw = bound(.19 + (a.p.x - center.x) * sign * .0058, .025, .435);
            turn =
                bound(atan2(cross + 4600 * sin(neutralYaw), dot + 4600 * cos(neutralYaw)), -.18, .48);
        }

        // Ease off after contact instead of repeatedly chasing the centre
        // of the tablet between neighboring notes.
        const Palm &prev = io.pose.palm[h];
        double off = 0.965 * (1 - smooth(activity / .62));
        center = center + (prev.p - center) * off;
        turn += (prev.yaw - turn) * off;
        center.z = 39.7 - 1.85 * activity;
        yielding[h] = 1 - .84 * activity;
        out.palm[h] = {center, turn};
    }
    part_palms(out, yielding[0], yielding[1]);
    for (int f = 0; f < 8; f++) {
        const Goal &g = io.target[f];
        int j = f / 2;
        double r = digit[j].r;
        m[f] = held(f) ? 0
                       : (g.mode == SLIDE    ? .24
                          : g.mode == INTENT ? .18
                          : g.mode == AIM    ? .053 + 2.20 * sq(1 - weight(f))
                                             : 2.4);
        if (held(f)) {
            out.pad[f] = io.pose.pad[f];
            continue;
        }
        V free = neutral(out.palm[f % 2], f, r + lift[j]);
        if (g.mode == REST) {
            // A passive ring follows a moving middle more than an index.
            double pull = 0, relax = 0;
            for (int n = f - 2; n <= f + 2; n += 4) {
                if (n < 0 || n >= 8 || !weight(n))
                    continue;
                double amount = (j == 2 ? .26 : j == 1 ? .16 : .11) * unit(weight(n));
                V near = neutral(out.palm[f % 2], n, 0);
                pull += amount * (io.target[n].y - near.y);
                relax += amount * 4;
            }
            free.y += bound(pull, -5, 5);
            free.z -= relax;
            out.pad[f] = free;
        } else {
            double gap = (g.mode == INTENT || g.mode == SLIDE)
                             ? 0
                             : .24 + lift[j] * smooth((g.eta - .080) / .105);
            if (!on_screen(f)) {
                double travel = sqrt(sq(g.x - io.pose.pad[f].x) + sq(g.y - io.pose.pad[f].y));
                gap = hi(gap, 4.8 * smooth((travel - 9) / 22));
                // Lift before repeating a press, even at the same location.
                gap = hi(gap, 5.2 * (1 - smooth((since[f] - .014) / .022)));
            }
            double aim = g.mode == AIM ? .22 + .78 * smooth((.276 - g.eta) / .159) : 1;
            out.pad[f] = {free.x + (g.x - free.x) * aim, free.y + (g.y - free.y) * aim, r + gap};
        }
    }
    project(out, m, 12, .51);
}
// Damped approach in Cartesian space. Use speed and braking distance limits
// before projecting the complete pose into its anatomical workspace.
V advance(V x, V goal, V v, double dt, double speed, double accel, double gain) {
    V d = goal - x;
    double dist = d.length();
    if (dist < 1e-6 && v.norm2() < 1e-4)
        return goal;
    double target = lo(speed, lo(gain * dist, sqrt(1.62 * accel * dist)));
    V desired = d * (target / hi(.000001, dist));
    V next = (v + (desired - v).limit(accel * dt)).limit(speed);
    V delta = next * dt;
    if (delta.dot(d) > d.norm2() && delta.length() <= dist + .7)
        return goal;
    return x + delta;
}
int rates(const Rig &start, const Rig &r, double dt) {
    int mask = 0;
    for (int h = 0; h < 2; h++) {
        if ((r.hand[h][21].p - start.hand[h][21].p).norm2() > sq(airSpeed * dt) + 1e-8)
            mask |= h ? 170 : 85;
    }
    for (int f = 0; f < 8; f++) {
        auto &a = start.angles[f], &b = r.angles[f];
        if (fabs(a.side - b.side) > dt * maxSpreadRate ||
            fabs(a.knuckle - b.knuckle) > dt * maxMcpRate || fabs(a.pip - b.pip) > dt * maxPipRate ||
            fabs(a.dip - b.dip) > dt * maxDipRate)
            mask |= 1 << f;
    }
    return mask;
}
int allowed(const Pose &p, Rig &r, double dt) {
    int mask = valid(p, r);
    mask |= rates(io.rig, r, dt);
    for (int f = 0; f < 8; f++) {
        double speed = on_screen(f) ? lo(padSpeed, 3.6 * width) : airSpeed;
        if ((p.pad[f] - io.pose.pad[f]).norm2() > sq(speed * dt) + 1e-8)
            mask |= 1 << f;
    }
    for (int h = 0; h < 2; h++) {
        V m = p.palm[h].p - io.pose.palm[h].p;
        V wrist = r.hand[h][0].p - io.rig.hand[h][0].p;
        if (m.norm2() > sq(hSpeed * dt) + 1e-8 || wrist.norm2() > sq(625 * dt) + 1e-8)
            mask |= h ? 170 : 85;
    }
    // A shaft can approach its neighbour in the middle of a motion even
    // when both end poses clear it. Check again at 240 Hz or faster.
    if (!mask) {
        Rig mid;
        mask = valid(mix(io.pose, p, .5), mid);
    }
    return mask;
}
void tick(const Pose &target, const double *mass, double dt) {
    const Pose &p = io.pose;
    Pose proposal = p;
    for (int h = 0; h < 2; h++) {
        const auto &a = p.palm[h], &b = target.palm[h], &v = velocity.palm[h];
        auto &next = proposal.palm[h];
        next.p = advance(a.p, b.p, v.p, dt, hSpeed * .967, 9800, 30);
        next.p.z = bound(next.p.z, hi(36.5, a.p.z - zSpeed * dt), lo(43.5, a.p.z + zSpeed * dt));
        double aim = bound((b.yaw - a.yaw) * 19, -yawSpeed, yawSpeed);
        next.yaw = bound(a.yaw + dt * bound(aim, v.yaw - 60 * dt, v.yaw + 60 * dt), -.225, .55);
    }
    for (int f = 0; f < 8; f++) {
        if (held(f))
            continue;
        int mode = (int)io.target[f].mode;
        double gain = mode == SLIDE ? 1 / dt : mode == REST ? 25 : mode == INTENT ? 97 : 67;
        double speed = mode == SLIDE ? lo(padSpeed, 3.6 * width) : airSpeed;
        V q = advance(p.pad[f], target.pad[f], velocity.pad[f], dt, speed * .98,
                      mode == SLIDE ? 15600 : 18100, gain);
        double floor = digit[f / 2].r;
        q.z = mode == SLIDE ? floor : bound(q.z, floor + .07, floor + 14.5);
        proposal.pad[f] = q;
    }
    project(proposal, mass, 3, .42);
    for (int h = 0; h < 2; h++) {
        V x = p.palm[h].p;
        proposal.palm[h].p = x + (proposal.palm[h].p - x).limit(hSpeed * dt);
    }
    for (int f = 0; f < 8; f++) {
        double speed = on_screen(f) ? lo(padSpeed, 3.6 * width) : airSpeed;
        V x = p.pad[f], move = proposal.pad[f] - x;
        // A slide can brake or stop. Projection must never displace it into
        // an unrelated lane, the device bezel or a reserved system gesture.
        if (io.target[f].mode == SLIDE) {
            V intent = {io.target[f].x - x.x, io.target[f].y - x.y, 0};
            move = intent * unit(move.dot(intent) / hi(1e-10, intent.norm2()));
        }
        proposal.pad[f] = x + move.limit(speed * dt);
    }
    Pose step = proposal;
    Rig test;
    int bad = allowed(step, test, dt);
    // A candidate can never become a command just because the optimizer
    // ran out of iterations. Advance only the safe part of each hand.
    if (bad) {
        blocked++;
        double portion[2] = {1, 1};
        for (int it = 0; bad && it < 16; it++) {
            for (int h = 0; h < 2; h++)
                if (bad & (h ? 170 : 85)) {
                    double k = portion[h] = portion[h] < .016 ? 0 : portion[h] * .5;
                    Pose part = mix(p, proposal, k);
                    step.palm[h] = part.palm[h];
                    for (int f = h; f < 8; f += 2)
                        step.pad[f] = part.pad[f];
                }
            bad = allowed(step, test, dt);
        }
    }
    if (bad) {
        step = p;
        test = io.rig;
    }
    for (int h = 0; h < 2; h++) {
        velocity.palm[h].p = (step.palm[h].p - p.palm[h].p) * (1 / dt);
        velocity.palm[h].yaw = (step.palm[h].yaw - p.palm[h].yaw) / dt;
    }
    for (int f = 0; f < 8; f++) {
        velocity.pad[f] = (step.pad[f] - p.pad[f]) * (1 / dt);
        since[f] = on_screen(f) ? 0 : since[f] + dt;
    }
    io.pose = step;
    io.rig = test;
    frames++;
}
} // namespace
API(step) int step(double elapsed) {
    if (!(elapsed > 0 && elapsed <= 10))
        return -1;
    for (int f = 0; f < 8; f++) {
        const auto &g = io.target[f];
        if (!(g.mode >= 0 && g.mode <= 5 && g.x >= -600 && g.x <= 600 && g.y >= -600 && g.y <= 600 &&
              g.confidence >= 0 && g.confidence <= 2 && g.eta >= -2 && g.eta <= 2))
            return -1;
    }
    double dt = last_dt = lo(elapsed, 1. / 25);
    prior = io.pose;
    Pose target;
    double mobility[8];
    want(target, mobility);
    int sub = (int)ceil(dt * 120);
    for (int i = 0; i < sub; i++)
        tick(target, mobility, dt / sub);
    for (int f = 0; f < 8; f++) {
        double gap = io.pose.pad[f].z - digit[f / 2].r;
        lifted[f] = on_screen(f) ? 0 : hi(lifted[f], gap);
    }
    return 0;
}
// Touchdown is the last part of descent. The game only receives the X/Y
// coordinates already reached by this digit. It cannot teleport to the note.
API(press) int press(int f, int commit) {
    if (f < 0 || f >= 8 || since[f] < .039 || lifted[f] < 2.35)
        return 0;
    double r = digit[f / 2].r;
    const auto &v = velocity.pad[f];
    double dh = io.pose.pad[f].z - r;
    if (dh > lo(2.25, 340 * last_dt) || v.z > 20)
        return 0;
    Pose down = io.pose;
    down.pad[f].z = r;
    if ((down.pad[f] - prior.pad[f]).length() > last_dt * airSpeed + .00001)
        return 0;
    Rig test, start, mid;
    forward(prior, start);
    if (valid(down, test) || rates(start, test, last_dt) || valid(mix(prior, down, .5), mid))
        return 0;
    if (commit) {
        io.pose = down;
        io.rig = test;
        velocity.pad[f] = {};
        since[f] = 0;
        lifted[f] = 0;
    }
    return 1;
}
