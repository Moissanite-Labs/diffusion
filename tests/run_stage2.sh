#!/usr/bin/env bash
# Full native replay: AVX-512-capable x86-64, GNU g++ with C++20/OpenMP,
# GNU Make and Python 3.14. ARM hosts cannot run the native engine.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python3 -I -B -W error "$root/tests/test_stage2_audit.py"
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
    python3 -c 'from pathlib import Path; import hashlib, sys; p = Path(sys.argv[1]); print(hashlib.sha256(p.read_bytes()).hexdigest(), p)' "$tmp/$mode"
done
cmp "$tmp/A" "$tmp/B"
cmp "$tmp/A" "$tmp/C"
cat "$tmp/A"
echo 'PASS: three isolated surprise replay modes have identical stdout'
