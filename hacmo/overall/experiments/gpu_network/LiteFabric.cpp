// SPDX-License-Identifier: MIT
#include "congestion_aware/LiteFabric.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

using namespace NetworkAnalyticalCongestionAware;

LiteFabric::LiteFabric(const int width, const int domains, const Bandwidth local_bw, const Bandwidth nic_bw,
                       const Latency local_latency, const Latency fabric_latency) noexcept
    : width(width), domains(domains) {
    if (width < 2 || domains < 1 ||
        (static_cast<long long>(width) + 2) * domains + 1 > std::numeric_limits<int>::max() ||
        !(local_bw > 0 && nic_bw > 0 && std::isfinite(local_bw) && std::isfinite(nic_bw)) ||
        !(local_latency > 0 && fabric_latency > 0 &&
          std::isfinite(local_latency) && std::isfinite(fabric_latency) &&
          local_latency == std::floor(local_latency) && fabric_latency == std::floor(fabric_latency))) {
        std::cerr << "[Error] LiteFabric requires valid rates, dimensions and positive integral hop ns\n";
        std::exit(EXIT_FAILURE);
    }
    npus_count = width * domains;
    devices_count = domains == 1 ? npus_count + 1 : spine() + 1;
    // Match the original one-dimensional p2p_only.json scheduling and rank IDs.
    // Physical grouping is used only below Sys, inside the network backend.
    dims_count = 1;
    npus_count_per_dim = {npus_count};
    bandwidth_per_dim = {domains == 1 ? local_bw : nic_bw};
    instantiate_devices();

    const auto pair = [this](DeviceId a, DeviceId b, Bandwidth rate, Latency latency, unsigned lanes) {
        devices[a]->connect(b, rate, latency, lanes);
        devices[b]->connect(a, rate, latency, lanes);
    };
    for (int gpu = 0; gpu < npus_count; ++gpu) {
        pair(gpu, local_switch(gpu), local_bw, local_latency, 1);
        if (domains > 1) {
            pair(gpu, gateway(gpu), nic_bw, fabric_latency, 1);
        }
    }
    // Each shared gateway has 'width' pooled lanes to a non-blocking spine.
    // One P2P flow uses one lane, each direction has a separate FIFO.
    if (domains > 1) {
        for (int d = 0; d < domains; ++d) {
            pair(gateway(d * width), spine(), nic_bw, fabric_latency, width);
        }
    }
}

Route LiteFabric::route(const DeviceId src, const DeviceId dst) const noexcept {
    if (src < 0 || src >= npus_count || dst < 0 || dst >= npus_count || src == dst) {
        std::cerr << "[Error] Invalid LiteFabric P2P endpoints " << src << " -> " << dst << '\n';
        std::exit(EXIT_FAILURE);
    }
    if (src / width == dst / width) {
        return {devices[src], devices[local_switch(src)], devices[dst]};
    }
    return {devices[src], devices[gateway(src)], devices[spine()], devices[gateway(dst)], devices[dst]};
}
