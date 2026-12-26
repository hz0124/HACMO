// SPDX-License-Identifier: MIT
// Stage-synchronous TP16 collective on all 256 ranks. This exercises the
// production network backend directly, not an ASTRA Sys or a kernel replay.
#include "congestion_aware/Helper.h"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

namespace {
constexpr int ranks = 256, group = 16;
constexpr ChunkSize payload = 32 * 7168 * 2;
constexpr std::array<int, 8> masks{1, 2, 4, 8, 8, 4, 2, 1};

struct Completion {
    EventQueue* queue;
    EventTime arrived;
    int calls;
};

void on_arrival(void* arg) {
    auto& done = *static_cast<Completion*>(arg);
    done.arrived = done.queue->get_current_time();
    ++done.calls;
}

void run(const std::string& name, int width) {
    const auto queue = std::make_shared<EventQueue>();
    Topology::set_event_queue(queue);
    const auto network = construct_topology(NetworkParser("" + name + "_lite.yaml"));
    if (network->get_npus_count() != ranks) throw std::runtime_error("wrong rank count");
    ChunkSize total = 0, external = 0;
    for (size_t stage = 0; stage < masks.size(); ++stage) {
        const int mask = masks[stage];
        const ChunkSize bytes = payload / (2 * mask);
        const auto start = queue->get_current_time();
        std::array<Completion, ranks> received{};
        int remote = 0;
        for (int src = 0; src < ranks; ++src) {
            const int dst = src ^ mask;
            const bool cross = src / width != dst / width;
            auto path = network->route(src, dst);
            if (src / group != dst / group || path.size() != (cross ? 5u : 3u))
                throw std::runtime_error("wrong TP16 rank or physical route");
            remote += cross;
            received[dst].queue = queue.get();
            network->send(std::make_unique<Chunk>(bytes, std::move(path), on_arrival, &received[dst]));
        }
        while (!queue->finished()) queue->proceed();
        const auto elapsed = queue->get_current_time() - start;
        for (const auto& c : received) {
            if (c.calls != 1 || c.arrived - start != elapsed)
                throw std::runtime_error("missing, duplicate or uneven completion");
        }
        if (remote != 0 && remote != ranks) throw std::runtime_error("mixed path stage");
        const ChunkSize rate = remote ? 50 : 450;
        const auto expected_ns = (remote ? 3500 : 1200) + (bytes + rate - 1) / rate;
        if (elapsed != expected_ns) throw std::runtime_error("stage duration mismatch");
        total += bytes;
        external += bytes * remote;
        std::cout << name << ',' << stage << ',' << mask << ',' << bytes << ',' << bytes * remote
                  << ',' << elapsed << ',' << queue->get_current_time() << '\n';
    }
    if (total != 860160 || external != (width == 8 ? ranks * 57344u : 0u))
        throw std::runtime_error("TP16 byte totals");
}
}  // namespace

int main() {
    std::cout << "platform,stage,xor,bytes_per_rank,cross_domain_bytes,elapsed_ns,cumulative_ns\n";
    run("dgx", 8);
    run("nvl72", 64);
}
