#pragma once
#include "congestion_aware/Link.h"
#include "congestion_aware/Chunk.h"
namespace NetworkAnalyticalCongestionAware {
struct Controller;
struct SideIO {
    static void start(int, std::shared_ptr<EventQueue>);
    static void inject(Chunk &, int, int, int, int);
    static bool enqueue(Link *, std::unique_ptr<Chunk> &);
    static void native(const Chunk &);
    static void after_events();
    static void delivered(const Chunk &);
    static void finish();
    static double bw(Link *l) { return l->bandwidth_Bpns; }
    static int latency(Link *l) { return int(l->latency); }
    static auto &pending(Link *l) { return l->pending_chunks; }
};
} // namespace NetworkAnalyticalCongestionAware
