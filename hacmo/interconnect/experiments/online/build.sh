#!/usr/bin/env bash
# Only the private build tree receives the online arbitration hooks.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
out=${1:?Specify a new experiment directory}
if [[ $# -gt 2 || ( $# == 2 && $2 != --buffered ) ]]; then
    echo "Usage: bash build.sh OUT [--buffered]" >&2
    exit 2
fi
mkdir -p "$out"
cd "$out"
mkdir source bin tests
# Exclude local build products (including a possible CMake cache).
tar -C "$root" --exclude=astra-sim/build/astra_analytical/build \
    --exclude=__pycache__ -cf - astra-sim scripts supernode_sim/tools | tar -xf - -C source
export TMPDIR="$PWD/tests"
build=source/astra-sim/build/astra_analytical/build
schema=source/astra-sim/extern/graph_frontend/chakra/schema/protobuf
protoc -I "$schema" --cpp_out="$schema" "$schema/et_def.proto"
build_backend() {
    bash source/scripts/build_astra_analytical.sh
    cp "$build/bin/AstraSim_Analytical_Congestion_Aware" "bin/$1"
}
build_backend stock
# Optional host-side ET buffering for repeated replays on a shared filesystem.
if [[ ${2:-} == --buffered ]]; then
    patch -d source -p1 --fuzz=0 --batch < "$here/buffer.patch"
fi
net=source/astra-sim/extern/network_backend/analytical
patch -d source -p1 --fuzz=0 --batch < "$here/astra.patch"
cp "$here/SideIO.h" "$net/include/astra-network-analytical/congestion_aware/"
cp "$here/SideIO.cpp" "$net/congestion_aware/network/"
build_backend online

g++ -std=c++17 -O3 -DNDEBUG -I"$net/include/astra-network-analytical" -I"$net/include" \
    "$here/selftest.cpp" "$build/lib/libAnalytical_Congestion_Aware.a" -o bin/selftest
for test in exact direct corner late hold tail transit assist plain plan plan_fifo; do
    policy=alg2_online
    if [[ $test == plain ]]; then policy=alg2_no_reuse; fi
    if [[ $test == plan* ]]; then policy=plan_lane; fi
    mkdir "tests/$test"
    (cd "tests/$test" && ALG_POLICY="$policy" ALG_PLAN="$PWD/plan.txt" \
        ALG_NS=20 ALG_PIPE=20 ALG_BETA=0.5 ALG_EPS=0.01 \
        ../../bin/selftest "$test")
done
