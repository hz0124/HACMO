// Link this with the experimental ASTRA-Sim analytical library. This translation
// unit includes the identical controller so it can test the actual allocators.
#include "SideIO.cpp"
#include "congestion_aware/RailOptimizedSwitchMesh.h"
using namespace NetworkAnalyticalCongestionAware;
shared_ptr<RailOptimizedSwitchMesh> top;
struct Flow {
    int a, b;
    U bytes, end = 0;
    int step = 0;
};
static void done(void *data) {
    auto *p = (Flow *)data;
    require(!p->end, "duplicate callback");
    p->end = C.now();
}
static void sendFlow(void *data) {
    auto *p = (Flow *)data;
    auto route = top->route(p->a, p->b);
    auto c = make_unique<Chunk>(p->bytes, route, done, data);
    SideIO::inject(*c, p->a, p->b, p->step * 1000000, route.size() - 1);
    top->send(move(c));
}
int main(int argc, char **argv) {
    require(argc == 2, "case");
    string name = argv[1];
    if (name == "exact") {
        for (int a = 0; a <= 6; ++a)
            for (int b = 0; b <= 6; ++b)
                for (int c = 0; c <= 6; ++c)
                    for (int d = 0; d <= 6; ++d) {
                        Vec q{F(a), F(b), F(c), F(d)}, t{0, F(b), F(c), 0};
                        Vec x = allocate(ALG, 4, 10, .5L, .01L, q, t);
                        auto phi = [&](const Vec &v) {
                            F cost = 0;
                            for (int i = 0; i < 4; i++)
                                cost += (q[i] + t[i] / 2) / (v[i] + .01L);
                            return cost;
                        };
                        for (int i = 0; i <= 4; i++)
                            for (int j = 0; j <= 4 - i; j++)
                                for (int h = 0; h <= 4 - i - j; h++)
                                    require(phi(x) <=
                                                phi({F(i), F(j), F(h), F(4 - i - j - h)}) + 1e-12L,
                                            "marginal optimum");
                    }
        require(allocate(ALG, 4, 10, .5L, .01L, {1, 1, 0, 0}, {1, 0, 0, 0}) == Vec{2, 2, 0, 0},
                "2+2");
        require(allocate(ALG, 4, 10, .5L, .01L, {10, 1, 0, 0}, {}) == Vec{3, 1, 0, 0}, "3+1");
        cout << "PASS 2401 demands x 35 integer allocations and 2+2, 3+1 hand cases\n";
        return 0;
    }
    auto q = make_shared<EventQueue>();
    Topology::set_event_queue(q);
    top = make_shared<RailOptimizedSwitchMesh>(
        16, 16, 500, 2000, 2000, 500,
        vector<int>{0, 1, 2, 3, 3, 7, 11, 15, 15, 14, 13, 12, 12, 8, 4, 0}, vector<double>(16, 1));
    bool planned = name == "plan" || name == "plan_fifo";
    if (planned) {
        ofstream plan("plan.txt");
        plan << "1 2\n";
        for (int w = 0; w < 2; ++w)
            for (int edge = 0; edge < 64; ++edge)
                plan << (w ? "0.5 1.5 1.5 0.5\n" : "0.5 2 1 0.5\n");
    }
    SideIO::start(16, q);
    Flow a{1, 17, 7168}, b{2, 18, 7168};
    if (planned) {
        if (name == "plan_fifo")
            b = a;
        b.step = 1;
        q->schedule_event(2, sendFlow, &b);
    }
    if (name == "corner")
        a = {0, 16, 7168};
    if (name == "assist" || name == "plain") {
        a = {0, 1, 40 * 7168};
        b = {0, 1, 7168};
    }
    if (name == "hold") {
        a = {1, 17, 64 * 7168};
        C.eps = 1;
    }
    if (name == "transit")
        a = {5, 21, 7168};
    if (name == "tail") {
        a = {1, 17, 14 * 7168};
    }
    q->schedule_event(name == "late" ? 21 : 1, sendFlow, &a);
    if (name == "assist" || name == "plain" || name == "hold")
        q->schedule_event(1, sendFlow, &b);
    while (!q->finished()) {
        q->proceed();
        SideIO::after_events();
    }
    SideIO::finish();
    // The second window must wait a slot on both a shared edge and a shared FIFO.
    // Window 0 takes 7 ns per hop at two ports, window 1 takes 9 ns at 1.5 ports.
    if (planned)
        require(a.end == 4087 && b.end == 4109, "window isolation");
    if (name == "direct")
        require(a.end == 4084, "20+4+2020->2060+4+2020");
    if (name == "late")
        require(a.end == 4104, "no future");
    if (name == "corner")
        require(a.end == 4082, "8 granted ports at corner");
    if (name == "tail")
        require(a.end == 4167, "47 ns split in 3 quanta each way");
    if (name == "hold")
        require(C.deferred == 20 && C.resumed == 2 && b.end > 0 && a.end > 0, "retention");
    if (name == "transit")
        require(C.step[0].transit == 2 * a.bytes, "transit only");
    if (name == "assist")
        require(C.assistedChunks == 1 && b.end == 544 && a.end == 634, "idle port second only");
    if (name == "plain")
        require(!C.assistedChunks && b.end == 637 && a.end == 634, "FIFO");
    cout << "PASS " << name << " completion_ns " << a.end << ' ' << b.end << " deferred "
         << C.deferred << " resumed " << C.resumed << "\n";
}
