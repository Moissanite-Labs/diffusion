#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
flags=()
case "$(uname -m)" in
    x86_64|i?86) flags+=(-march=native) ;;
    aarch64|arm64) flags+=(-mcpu=native) ;;
esac
if [[ ${PORTABLE:-0} == 1 ]]; then flags=(-DPORTABLE); fi
"${CXX:-g++}" -std=c++20 -O3 "${flags[@]}" -funroll-loops -fno-trapping-math \
    -fopenmp -shared -fPIC kernel.cpp -o kernel.so
