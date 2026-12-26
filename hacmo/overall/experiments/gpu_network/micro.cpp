// SPDX-License-Identifier: MIT
// Exercise the production parser, factory, route, directed links and event queue.
#include "congestion_aware/Helper.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

using Times = std::vector<EventTime>;
struct Flow {
    int src, dst;
    ChunkSize bytes;
    EventTime expected_ns;
};
struct Observation {
    EventQueue* queue;
    EventTime actual = 0;
    int callbacks = 0;
};

static void check(bool valid, const std::string& detail) {
    if (!valid) throw std::runtime_error(detail);
}

static void arrived(void* arg) {
    auto& o = *static_cast<Observation*>(arg);
    ++o.callbacks;
    o.actual = o.queue->get_current_time();
}

static auto network(const std::string& file) {
    return construct_topology(NetworkParser(file));
}

static void probe(const std::string& file, const std::string& name, const std::vector<Flow>& flows,
                  const Times& expected_events = {}) {
    auto queue = std::make_shared<EventQueue>();
    Topology::set_event_queue(queue);
    auto net = network(file);
    std::vector<Observation> observed(flows.size(), Observation{queue.get()});
    for (size_t i = 0; i < flows.size(); ++i) {
        const auto& f = flows[i];
        auto path = net->route(f.src, f.dst);
        net->send(std::make_unique<Chunk>(f.bytes, std::move(path), arrived, &observed[i]));
    }
    Times events;
    while (!queue->finished()) {
        queue->proceed();
        events.push_back(queue->get_current_time());
    }
    check(expected_events.empty() || events == expected_events, file + " " + name + " hop events");
    std::cout << file << " " << name << " n=" << flows.size() << " ns";
    for (size_t i = 0; i < flows.size(); ++i) {
        const auto& f = flows[i];
        const auto& o = observed[i];
        check(o.callbacks == 1 && o.actual == f.expected_ns,
              file + " " + name + " flow=" + std::to_string(i) + " got " + std::to_string(o.actual)
              + " expected " + std::to_string(f.expected_ns));
        if (flows.size() <= 5 || i < 2 || i + 2 >= flows.size()) std::cout << " " << o.actual;
        else if (i == 2) std::cout << " ...";
    }
    if (!expected_events.empty()) {
        std::cout << " event_ns";
        for (const auto t : events) std::cout << " " << t;
    }
    std::cout << " PASS\n";
}

static void routes(const std::string& file, int width) {
    const auto net = network(file);
    const auto domains = 256 / width;
    check(net->get_npus_count() == 256 && net->get_dims_count() == 1 &&
          net->get_npus_count_per_dim() == std::vector<int>{256}, "P2P logical IDs");
    check(net->get_devices_count() == (width == 256 ? 257 : 257 + domains * 2), "device count");
    int count = 0;
    for (int s = 0; s < 256; ++s) {
        for (int d = 0; d < 256; ++d) {
            if (s == d) continue;  // local tokens do not have ET sends
            const auto path = net->route(s, d);
            std::vector<int> ids;
            for (const auto& dev : path) ids.push_back(dev->get_id());
            const auto want = s / width == d / width ?
                std::vector<int>{s, 256 + s / width, d} :
                std::vector<int>{s, 256 + domains + s / width, 256 + 2 * domains, 256 + domains + d / width, d};
            check(ids == want, file + " physical route IDs");
            ++count;
        }
    }
    std::cout << file << " endpoint_pairs=" << count << " PASS\n";
}

static void lite(const std::string& file, int w) {
    routes(file, w);
    probe(file, "local", {{0, w - 1, 450000, 2200}}, {600, 2200});
    probe(file, "cross", {{w - 1, w, 450000, 12500}}, {875, 1750, 2625, 12500});
    probe(file, "ceiling", {{255, 0, 51, 3502}, {2, 1, 1, 1201}});
    probe(file, "local_tx_fifo", {{0, 1, 450000, 2200}, {0, 2, 450000, 3200}});
    probe(file, "local_rx_fifo", {{0, 1, 450000, 2200}, {2, 1, 450000, 3200}});
    probe(file, "independent_local_nic_and_directions",
          {{0, 1, 450000, 2200}, {1, 0, 450000, 2200}, {0, w, 50000, 4500}, {w, 0, 50000, 4500}});
    probe(file, "tx_fifo", {{0, w, 50000, 4500}, {0, 2 * w, 50000, 5500}});
    probe(file, "rx_fifo", {{0, w, 50000, 4500}, {2 * w, w, 50000, 5500}});
    // The second 0-send waits at its source. Its downstream NIC must remain
    // available to the earlier-arriving third header, which was issued last.
    probe(file, "hop_fifo", {{0, w, 450000, 12500}, {0, w + 1, 50000, 13500}, {1, w + 1, 50000, 4500}});
    std::vector<Flow> duplex, incast;
    for (int i = 0; i < w; ++i) {
        duplex.push_back({i, w + i, 50000, 4500});
        duplex.push_back({w + i, i, 50000, 4500});
        incast.push_back({i, w, 50000, static_cast<EventTime>(4500 + 1000 * i)});
    }
    // The w+1th header targets an idle NIC but all w shared domain lanes
    // are occupied by incast for 1000 ns. Another domain must not stall.
    incast.push_back({2 * w, w + 1, 50000, 5500});
    incast.push_back({2 * w + 1, 3 * w, 50000, 4500});
    probe(file, "aggregate_duplex", duplex);
    probe(file, "shared_port_contention", incast);
}

int main(int argc, char** argv) {
    try {
        if (argc == 3) {
            const auto ignored = network("dgx_lite.yaml")->route(std::stoi(argv[1]), std::stoi(argv[2]));
            return 0;  // for the negative tests, an accepted route is a failure
        }
        lite("dgx_lite.yaml", 8);
        lite("nvl72_lite.yaml", 64);
        routes("dgx_flat.yaml", 256);
        routes("nvl72_flat.yaml", 256);
        probe("dgx_flat.yaml", "flat_si", {{0, 255, 450000, 12500}}, {1750, 12500});
        probe("nvl72_flat.yaml", "flat_si", {{0, 255, 450000, 3700}}, {600, 3700});
        // Original Switch uses floor(bytes/(nominal * 2^30/1e9)) on BOTH hops.
        probe("../../configs/network/dgx_h200_32x8.yaml", "legacy_switch",
              {{0, 255, 450000, 23762}});
        probe("../../configs/network/nvl72_4x64.yaml", "legacy_switch",
              {{0, 255, 450000, 7056}});
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 2;
    }
}
