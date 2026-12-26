#!/usr/bin/env bash
# Build a private copy with write completions. Leave the conference library alone.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../../.." && pwd -P)
cd "$repo"
work="$repo/ae/work/prefetch_contention"
mkdir -p "$work"
# Reuse the offline build recipe with the pinned dependencies and trace frontend.
scratch=$(mktemp -d "$work/compile.XXXXXXXX")
mkdir -p "$scratch/scripts" "$scratch/third_party"
cp scripts/build_ramulator2.sh "$scratch/scripts/"
cp -R third_party/ramulator2 "$scratch/third_party/"
ln -s "$repo/third_party/ramulator2-deps" "$scratch/third_party/"
ln -s "$repo/supernode_sim" "$scratch/"
patch -p1 -d "$scratch/third_party/ramulator2" < "$here/write-completion.patch"
JOBS=${JOBS:-4} bash "$scratch/scripts/build_ramulator2.sh"
ram="$scratch/build/third_party/ramulator2-src"
deps="$repo/third_party/ramulator2-deps"
"${CXX:-g++}" -std=c++20 -O3 -I"$ram/src" -I"$deps/yaml-cpp/include" -I"$deps/spdlog/include" \
    "$here/replay.cpp" -L"$ram" -Wl,-rpath,'$ORIGIN' -lramulator -pthread -o "$scratch/replay"
cp "$ram/libramulator.so" "$scratch/"
printf 'Built %s\n' "$scratch/replay"
printf '%s\n' "$scratch/replay" > "$work/engine.txt"
