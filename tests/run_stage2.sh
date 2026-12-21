#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
native="$root/cpp20/stage2_neural"
tmp=$(mktemp -d "$native/.stage2-test.XXXXXX")
export TMPDIR="$tmp"
cleanup() {
    make -C "$native" clean
    rm -rf "$tmp"
}
trap cleanup EXIT

make -C "$native" clean
make -C "$native" test

verifier="$root/verifiers/verify_stage2_surprise_peel.py"
python3 -I -B "$verifier" > "$tmp/A"
python3 -I -O -B "$verifier" > "$tmp/B"
python3 -I -B -W error "$verifier" > "$tmp/C"
for mode in A B C; do
    grep -Fx 'PASS 537983 exact integer/rational checks' "$tmp/$mode"
    sha256sum "$tmp/$mode"
done
cmp "$tmp/A" "$tmp/B"
cmp "$tmp/A" "$tmp/C"
cat "$tmp/A"
echo 'PASS: three isolated surprise replay modes have identical stdout'
