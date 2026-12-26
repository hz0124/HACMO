// SPDX-License-Identifier: MIT
#pragma once
#include "congestion_aware/Topology.h"

namespace NetworkAnalyticalCongestionAware {

// Contiguous groups of GPUs with separate full-duplex switch and NIC ports.
// The ASTRA frontend still sees a single flat rank space for P2P workloads.
class LiteFabric final : public Topology {
  public:
    LiteFabric(int width, int domains, Bandwidth local_bw, Bandwidth nic_bw,
               Latency local_latency, Latency fabric_latency) noexcept;
    [[nodiscard]] Route route(DeviceId src, DeviceId dst) const noexcept override;

  private:
    int width;
    int domains;
    DeviceId local_switch(DeviceId gpu) const { return npus_count + gpu / width; }
    DeviceId gateway(DeviceId gpu) const { return local_switch(gpu) + domains; }
    DeviceId spine() const { return npus_count + 2 * domains; }
};
}  // namespace NetworkAnalyticalCongestionAware
