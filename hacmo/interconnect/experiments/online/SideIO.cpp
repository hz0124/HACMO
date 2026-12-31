// Experimental overlay for HACMO's congestion-aware ASTRA-Sim build.
// Native topology, device route, directed mesh Links, Chakra dependencies,
// event queue and Chunk arrival/send/receive callbacks remain authoritative.
#include "congestion_aware/SideIO.h"
#include "congestion_aware/Device.h"
#include "common/NetworkFunction.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <utility>
using namespace std;
namespace NetworkAnalyticalCongestionAware {
using U = uint64_t;
using F = long double;
using Vec = array<F, 8>;
static void require(bool ok, const char *msg) {
    if (!ok) {
        cerr << "SIDE_IO_ERROR " << msg << endl;
        abort();
    }
}
static F total(const Vec &v) { return accumulate(v.begin(), v.end(), F(0)); }
enum Mode { OFF, FIXED, PORT, GP, GL, LANE, ALG, PLAN };
// Solve one side from a single snapshot. x is in port equivalents.
// For a grant of size u, the marginal cost decrease is d*u/(z*(z+u)),
// z = x + epsilon. The common factor u cancels in the comparison.
static Vec allocate(Mode m, int k, int lanes, F beta, F eps, const Vec &q, const Vec &t) {
    Vec x{}, d = q;
    if (m == FIXED) {
        fill_n(x.begin(), k, F(1));
        return x;
    }
    if (total(q) == 0)
        return x;
    if (m == LANE) {
        F s = total(q);
        for (int i = 0; i < k; ++i)
            x[i] = k * q[i] / s;
    } else {
        int parts = m == GL ? lanes : 1;
        int left = k * parts;
        if (m == PORT)
            for (int i = 0; i < k; ++i)
                if (q[i] > 0) {
                    x[i] = 1;
                    --left;
                }
        if (m == ALG)
            for (int i = 0; i < k; ++i)
                d[i] += beta * t[i];
        F unit = 1.L / parts;
        for (; left; --left) {
            int best = -1;
            F gain = 0;
            for (int i = 0; i < k; ++i) {
                F z = x[i] + eps;
                F delta = m == PORT ? q[i] / (x[i] + 1) : d[i] / (z * (z + unit));
                if (delta > gain) {
                    gain = delta;
                    best = i;
                }
            }
            require(best >= 0, "no positive priority");
            x[best] += unit;
        }
    }
    require(fabsl(total(x) - k) < 1e-12L, "K budget");
    return x;
}
struct Packet {
    unique_ptr<Chunk> ch;
    F left;
};
struct Q {
    deque<Packet> fifo;
    F bytes = 0;
};
struct Bin {
    Q up, down;
    U transit = 0;
    int sides = 0;
    int window = 0;
    F rate = 0, occupied = 0;
    F weight() const { return 1.L / sides; }
};
struct Edge {
    int die[8]{};
    Link *along[8][2]{};
    Vec x{};
};
struct Stats {
    U count = 0, bytes = 0, callbacks = 0, delivered = 0, cross = 0, expectedMesh = 0, mesh = 0,
      assisted = 0, tx = 0, rx = 0, transit = 0;
    U first = ~U(0), last = 0;
};
struct Controller {
    shared_ptr<EventQueue> queue;
    int k, n, bw, ne, period, pipe;
    F beta, eps, speed; // alpha = 1. Speed is bytes/ns per port.
    Mode mode;
    bool reuse;
    int firstStep = 112, span = 1, windows = 16;
    vector<Vec> grants;
    void load_plan() {
        const char *path = getenv("ALG_PLAN");
        require(path && path[0] == '/', "expected absolute ALG_PLAN path");
        ifstream in(path);
        require((in >> span >> windows) && ((span == 1 && (windows == 2 || windows == 16)) ||
                                           (span == 8 && windows == 2)), "plan dimensions");
        grants.resize(windows * ne);
        for (auto &x : grants) {
            for (int i = 0; i < k; ++i)
                require((in >> x[i]) && x[i] > 0, "plan entries");
            require(fabsl(total(x) - k) < 1e-9L, "plan budget");
        }
        require((in >> ws).eof(), "extra plan entries");
    }
    int front(const Q &q) const {
        return q.fifo.empty() ? windows : q.fifo.front().ch->step / span;
    }
    int first(const Bin &b) const { return min(front(b.up), front(b.down)); }
    Edge edge[64];
    Bin bin[256];
    Stats step[17]; // 16+control
    U next = ~U(0), rounds = 0, active = 0, nonuniform = 0, deferred = 0, resumed = 0, stalled = 0;
    U assistedChunks = 0, samples = 0;
    F worst = 0, grantedBytes = 0, chargedBytes = 0, reusedBytes = 0;
    ofstream trace;
    bool blocked[256]{};
    U now() const { return queue->get_current_time(); }
    void arm(U t) {
        if (next != ~U(0)) {
            require(next <= t, "late timer");
            return;
        }
        next = t;
        queue->schedule_event(t, [](void *) {}, nullptr);
    }
    void wake() {
        if (next == ~U(0))
            arm((now() + period - 1) / period * period);
    }
    void init(int dpw, shared_ptr<EventQueue> q) {
        require(dpw == 16 || dpw == 64, "dies per wafer");
        queue = move(q);
        n = dpw;
        k = (int)sqrt(dpw);
        ne = 4 * 256 / dpw;
        require((k == 4 || k == 8) && n == k * k, "geometry");
        bw = k == 4 ? 500 : 900;
        speed = bw_GBps_to_Bpns(bw);
        string name = getenv("ALG_POLICY") ? getenv("ALG_POLICY") : "off";
        if (const char *step = getenv("ALG_FIRST_STEP")) {
            require(string(step) == "0" || string(step) == "112", "first step");
            firstStep = atoi(step);
        }
        if (name == "off")
            mode = OFF;
        else if (name == "plan_lane") {
            mode = PLAN;
            load_plan();
        }
        else if (name == "rail_budget")
            mode = FIXED;
        else if (name == "port_exit")
            mode = PORT;
        else if (name == "greedy_port")
            mode = GP;
        else if (name == "greedy_lane")
            mode = GL;
        else if (name == "lane_exit")
            mode = LANE;
        else
            mode = ALG;
        reuse = name == "alg2_online";
        require(mode != ALG || reuse || name == "alg2_no_reuse", "policy");
        period = getenv("ALG_NS") ? atoi(getenv("ALG_NS")) : 20;
        pipe = getenv("ALG_PIPE") ? atoi(getenv("ALG_PIPE")) : 20;
        beta = getenv("ALG_BETA") ? atof(getenv("ALG_BETA")) : .5;
        eps = getenv("ALG_EPS") ? atof(getenv("ALG_EPS")) : .01;
        require(period > 0 && pipe >= 0 && eps > 0 && beta >= 0, "parameters");
        for (int e = 0; e < ne; ++e)
            for (int i = 0; i < k; ++i) {
                int ids[] = {i, i * k + k - 1, n - k + i, i * k};
                int u = e / 4 * n + ids[e % 4];
                edge[e].die[i] = u;
                ++bin[u].sides;
            }
        trace.open("samples.csv");
        trace << "ns,edge,slot,die,q_bytes,transit_bytes,ports\n";
        trace << setprecision(14);
    }
    // Keep mesh Link::send itself. Only side-adjacent mesh queues can lend a
    // still-waiting LOCAL whole chunk to unused external port time.
    void register_mesh(int a, int b, Link *l) {
        int u = a % n, v = b % n, e = 4 * (a / n), i;
        if (u / k == v / k && (u / k == 0 || u / k == k - 1)) {
            e += (u / k == 0 ? 0 : 2);
            i = u % k;
        } else if (u % k == v % k && (u % k == 0 || u % k == k - 1)) {
            e += (u % k == 0 ? 3 : 1);
            i = u / k;
        } else
            return;
        edge[e].along[i][b > a] = l;
        wake();
    }
    bool enqueue(Link *l, unique_ptr<Chunk> &c) {
        if (mode == OFF)
            return false;
        int a = c->current_device()->get_id(), b = c->next_device()->get_id();
        if (a != 256 && b != 256) {
            if (reuse && c->step >= 0 && c->orig / n == c->final_id / n)
                register_mesh(a, b, l);
            return false;
        }
        // The two rail hops share switch 256. Attribute each hop to its boundary die.
        int u = a == 256 ? b : a;
        auto &d = bin[u];
        require(c->step >= 0 && d.sides && SideIO::latency(l) == 2000 &&
                    fabsl(SideIO::bw(l) - d.sides * speed) < 1e-8,
                "rail/config/control");
        bool tx = a != 256;
        Q &q = tx ? d.up : d.down;
        U bytes = c->get_size();
        if ((tx ? c->orig : c->final_id) != u) {
            d.transit += bytes;
            step[c->step].transit += bytes;
        }
        q.bytes += bytes;
        q.fifo.push_back({move(c), F(bytes)});
        wake();
        return true;
    }
    F serve(Q &q, F rate, bool tx, int window) {
        if (rate <= 0 || q.fifo.empty())
            return 0;
        F cap = rate * period, used = 0;
        while (!q.fifo.empty() && used < cap) {
            // Do not spend the rest of this slot on the next window's FIFO head.
            if (mode == PLAN && front(q) != window)
                break;
            auto &p = q.fifo.front();
            F take = min(p.left, cap - used);
            p.left -= take;
            used += take;
            q.bytes -= take;
            if (p.left > 1e-9L)
                break;
            auto &s = step[p.ch->step];
            (tx ? s.tx : s.rx) += p.ch->get_size();
            // No per-slice truncation. Round the cumulative service end up.
            auto end = U(ceill(used / rate - 1e-14L));
            require(end > 0 && end <= U(period), "serialization bounds");
            queue->schedule_event(now() + end + 2000 + pipe, Chunk::chunk_arrived_next_device,
                                  p.ch.release());
            q.fifo.pop_front();
        }
        if (q.fifo.empty()) {
            require(fabsl(q.bytes) < 1e-5L, "queue balance");
            q.bytes = 0;
        }
        require(used <= cap + 1e-8L, "per-direction service");
        return min(F(period), used / rate);
    }
    bool eligible(const Chunk &c) const { return c.step >= 0 && c.orig / n == c.final_id / n; }
    // Idle times are suffixes [start,P] of INDIVIDUAL full-duplex ports.
    // A later suffix can join serialization only after its own start.
    F assist(Edge &e, vector<F> start) {
        if (start.empty())
            return 0;
        Vec demand{}, x{};
        F byLink[8][2]{};
        for (int i = 0; i < k; i++)
            for (int h = 0; h < 2; h++)
                if (auto *l = e.along[i][h]) {
                    for (auto &c : SideIO::pending(l)) {
                        if (!eligible(*c))
                            break;
                        demand[i] += c->get_size();
                        byLink[i][h] += c->get_size();
                    }
                }
        if (total(demand) == 0)
            return 0;
        sort(start.begin(), start.end());
        vector<F> slots[8];
        for (F at : start) {
            int best = -1;
            F mx = 0;
            for (int i = 0; i < k; ++i) {
                F z = x[i] + eps, g = demand[i] / (z * (z + 1));
                if (g > mx) {
                    mx = g;
                    best = i;
                }
            }
            require(best >= 0, "reuse choice");
            ++x[best];
            slots[best].push_back(at);
        }
        F used = 0;
        for (int i = 0; i < k; ++i)
            if (x[i]) {
                auto &v = slots[i];
                F cap = 0, spent = 0;
                for (F t : v)
                    cap += speed * (period - t);
                for (int z = 0; z < 2; ++z) {
                    int h = z ^ (byLink[i][1] > byLink[i][0]);
                    if (!byLink[i][h])
                        continue;
                    Link *l = e.along[i][h];
                    auto &wait = SideIO::pending(l);
                    require(SideIO::latency(l) == 500, "mesh latency");
                    while (!wait.empty() && eligible(*wait.front())) {
                        auto &c = wait.front();
                        U size = c->get_size();
                        if (spent + size > cap)
                            break;
                        spent += size;
                        F end = 0, sum = 0;
                        for (int j = 0; j < int(v.size()); ++j) {
                            sum += v[j];
                            end = (spent / speed + sum) / (j + 1);
                            if (j + 1 == int(v.size()) || end <= v[j + 1])
                                break;
                        }
                        require(end > 0 && end <= period + 1e-10L, "idle suffix timing");
                        U arrival = now() + U(ceill(end - 1e-12L)) + SideIO::latency(l) + pipe;
                        step[c->step].assisted += size;
                        ++assistedChunks;
                        queue->schedule_event(arrival, Chunk::chunk_arrived_next_device,
                                              c.release());
                        wait.pop_front();
                    }
                }
                require(spent <= cap, "reuse capacity");
                used += spent;
            }
        return used;
    }
    void tick() {
        if (next != now())
            return;
        next = ~U(0);
        ++rounds;
        require(rounds < 2000000, "queues did not drain");
        // Snapshot ALL sides first. A corner contributes half its bytes to
        // each side, then the two grants feed one physical directed FIFO.
        for (int j = 0; j < ne; ++j) {
            Edge &e = edge[j];
            Vec q{}, t{};
            int window = windows;
            for (int i = 0; i < k; ++i) {
                auto &b = bin[e.die[i]];
                q[i] = (b.up.bytes + b.down.bytes) * b.weight();
                t[i] = b.transit * b.weight();
                if (mode == PLAN)
                    window = min(window, first(b));
            }
            // Only the offline control sees the precomputed grants. Each edge
            // serves the earliest window at its FIFO heads, including corners.
            if (mode == PLAN)
                e.x = window == windows ? Vec{} : grants[window * ne + j];
            else
                e.x = allocate(mode, k, bw / 50, beta, eps, q, t);
            if (total(q) > 0) {
                ++active;
                bool diff = false;
                for (int i = 0; i < k; ++i) {
                    diff |= fabsl(e.x[i] - 1) > 1e-12L;
                    auto &b = bin[e.die[i]];
                    if (mode == PLAN) {
                        if (first(b) != window)
                            continue;
                        b.window = window;
                    }
                    b.rate += e.x[i] * speed;
                }
                nonuniform += diff;
                if (samples < 32 || (active % 200003 == 0 && samples < 128)) {
                    ++samples;
                    for (int i = 0; i < k; ++i)
                        trace << now() << ',' << j << ',' << i << ',' << e.die[i] << ',' << q[i]
                              << ',' << t[i] << ',' << e.x[i] << '\n';
                }
            }
        }
        bool again = false;
        for (int u = 0; u < 256; ++u) {
            auto &b = bin[u];
            b.transit = 0;
            b.occupied = 0;
            if (!b.up.fifo.empty() || !b.down.fifo.empty()) {
                if (b.rate <= 0) {
                    ++deferred;
                    blocked[u] = true;
                } else if (blocked[u]) {
                    blocked[u] = false;
                    ++resumed;
                }
                F tx = serve(b.up, b.rate, true, b.window), rx = serve(b.down, b.rate, false, b.window);
                b.occupied = max(tx, rx); // One full-duplex pair, NOT two grants.
                again |= !b.up.fifo.empty() || !b.down.fifo.empty();
            }
            b.rate = 0;
        }
        for (int j = 0; j < ne; ++j) {
            Edge &e = edge[j];
            F used = 0, cap = k * speed * period;
            vector<F> idle;
            for (int i = 0; i < k; ++i) {
                F occupied = bin[e.die[i]].occupied;
                used += e.x[i] * speed * occupied;
                if (reuse && occupied < period) {
                    require(floorl(e.x[i]) == e.x[i], "fractional reuse");
                    for (int h = 0; h < int(e.x[i]); h++)
                        idle.push_back(occupied);
                }
            }
            if (reuse && total(e.x) == 0)
                idle.assign(k, 0);
            require(int(idle.size()) <= k, "double allocation");
            F aux = reuse ? assist(e, move(idle)) : 0;
            if (reuse && !again)
                for (int i = 0; i < k; ++i)
                    for (auto *l : e.along[i])
                        if (l && !SideIO::pending(l).empty())
                            again = true;
            require(used + aux <= cap + 1e-7L, "side oversubscription");
            worst = max(worst, (used + aux) / cap);
            grantedBytes += cap;
            chargedBytes += used;
            reusedBytes += aux;
        }
        if (again)
            arm(now() + period);
    }
    void finish() {
        for (int u = 0; u < 256; u++) {
            auto &b = bin[u];
            require(!blocked[u] && b.up.fifo.empty() && b.down.fifo.empty() && !b.up.bytes &&
                        !b.down.bytes,
                    "rail drain");
        }
        for (int j = 0; j < ne; j++)
            for (int i = 0; i < k; i++)
                for (auto *l : edge[j].along[i])
                    if (l)
                        require(SideIO::pending(l).empty(), "mesh drain");
        ofstream f("steps.csv");
        f << "step,count,bytes,callbacks,delivered,cross,expected_mesh,native_mesh,assisted,tx,rx,"
             "transit,first_ns,last_ns\n";
        for (int i = 0; i <= 16; i++) {
            Stats &s = step[i];
            if (!s.count)
                continue;
            require(s.count == s.callbacks && s.bytes == s.delivered && s.cross == s.tx &&
                        s.cross == s.rx && s.expectedMesh == s.mesh + s.assisted,
                    "conservation");
            f << (i == 16 ? -1 : i + firstStep) << ',' << s.count << ',' << s.bytes << ',' << s.callbacks
              << ',' << s.delivered << ',' << s.cross << ',' << s.expectedMesh << ',' << s.mesh
              << ',' << s.assisted << ',' << s.tx << ',' << s.rx << ',' << s.transit << ','
              << s.first << ',' << s.last << '\n';
        }
        ofstream g("budget.csv");
        g << "rounds,active,nonuniform,denied_queue_rounds,resumed,assisted_chunks,capacity_bytes,"
             "external_charged_bytes,reused_bytes,peak_fraction,pending\n";
        g << setprecision(16) << rounds << ',' << active << ',' << nonuniform << ',' << deferred
          << ',' << resumed << ',' << assistedChunks << ',' << grantedBytes << ',' << chargedBytes
          << ',' << reusedBytes << ',' << worst << ",0\n";
        trace.close();
        cerr << "SIDE_IO_OK " << rounds << " ticks " << assistedChunks << " assisted chunks\n";
    }
};
static Controller C;
void SideIO::start(int n, shared_ptr<EventQueue> q) { C.init(n, move(q)); }
void SideIO::inject(Chunk &c, int a, int b, int tag, int hops) {
    c.orig = a;
    c.final_id = b;
    c.step = tag < 500000000 ? tag / 1000000 : -1;
    require(c.step < C.span * C.windows, "step outside plan");
    int i = c.step < 0 ? 16 : c.step;
    U bytes = c.get_size();
    require(i >= 0 && i <= 16 &&
                ((c.step < 0 && bytes < 7168 && a / C.n == b / C.n) ||
                 (c.step >= 0 && c.step < 16 && bytes % 7168 == 0)),
            "ET tag or control");
    auto &s = C.step[i];
    ++s.count;
    s.bytes += bytes;
    s.first = min(s.first, C.now());
    if (a / C.n != b / C.n) {
        s.cross += bytes;
        hops -= 2;
    }
    require(hops >= 0, "hop count");
    s.expectedMesh += bytes * hops;
}
void SideIO::delivered(const Chunk &c) {
    auto &s = C.step[c.step < 0 ? 16 : c.step];
    ++s.callbacks;
    s.delivered += c.get_size();
    s.last = C.now();
}
bool SideIO::enqueue(Link *l, unique_ptr<Chunk> &c) { return C.enqueue(l, c); }
void SideIO::native(const Chunk &c) {
    auto &s = C.step[c.step < 0 ? 16 : c.step];
    if (c.current_device()->get_id() == 256)
        s.rx += c.get_size();
    else if (c.next_device()->get_id() == 256)
        s.tx += c.get_size();
    else
        s.mesh += c.get_size();
}
void SideIO::after_events() { C.tick(); }
void SideIO::finish() { C.finish(); }
} // namespace NetworkAnalyticalCongestionAware
