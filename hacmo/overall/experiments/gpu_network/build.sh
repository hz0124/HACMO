#!/usr/bin/env bash
# Build a private ASTRA-Sim copy. Keep the conference binary and source intact.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
out=${1:-"$repo/ae/work/gpu_network/build"}
jobs=${JOBS:-4}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be a positive integer" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
cd "$repo"
tar --exclude='astra-sim/build/astra_analytical/build' --exclude='__pycache__' \
    -cf - astra-sim scripts supernode_sim/tools | tar -xf - -C "$out"

cd "$out"
backend=astra-sim/extern/network_backend/analytical
patch -p1 --fuzz=0 < "$here/fabric.patch"
cp "$here/LiteFabric.cpp" "$backend/congestion_aware/topology/"
cp "$here/LiteFabric.h" "$backend/include/astra-network-analytical/congestion_aware/"

# The bundled build script queries nproc and caps its result at sixteen.
export jobs
nproc() { echo "$jobs"; }
export -f nproc
schema=astra-sim/extern/graph_frontend/chakra/schema/protobuf
protoc --proto_path="$schema" --cpp_out="$schema" "$schema/et_def.proto"
bash scripts/build_astra_analytical.sh

# Check real backend routes, arbitration and B32 TP16 rounds.
build="$out/astra-sim/build/astra_analytical/build"
cd "$here"
for test in micro tp16_micro; do
    "${CXX:-c++}" -std=c++17 -O2 -I"$out/$backend/include/astra-network-analytical" \
        -I"$out/$backend/extern/yaml-cpp/include" "$test.cpp" \
        "$build/lib/libAnalytical_Congestion_Aware.a" "$build/Analytical/yaml-cpp/libyaml-cpp.a" \
        -o "$build/$test"
    "$build/$test"
done
for pair in "-1 0" "0 256" "3 3"; do
    read -r src dst <<< "$pair"
    if output=$("$build/micro" "$src" "$dst" 2>&1); then
        echo "Invalid route accepted: $pair" >&2
        exit 1
    fi
    [[ "$output" == *"Invalid LiteFabric P2P endpoints"* ]]
    echo "reject $src -> $dst PASS"
done
