#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

check_suite() {
    local name=$1 expected=$2 pattern=$3
    shift 3
    local output
    output=$(python3 "$@" "verifiers/verify_${name}.py")
    if ! grep -Eq "$pattern" <<< "$output"; then
        printf '%s\n' "$output"
        return 1
    fi
    printf '%s: %s/%s PASS\n' "$name" "$expected" "$expected"
}

for mode in normal optimized warnings; do
    case "$mode" in
        normal) flags=(-I -B) ;;
        optimized) flags=(-I -O -B) ;;
        warnings) flags=(-I -B -W error) ;;
    esac
    check_suite diffusion_operators 159 '^  "exact_checks": 159,$' "${flags[@]}"
    check_suite flow_plc_diffusion_operators 31 '^FLOW_PLC_PASS=31$' "${flags[@]}"
    check_suite flow_plc_livelock_peel 32 '^PEEL_PASS=32$' "${flags[@]}"
    check_suite hone_verge_diffusion_loops 76 '^SUMMARY PASS 76 FAIL 0 TOTAL 76$' "${flags[@]}"
    check_suite relaminarization_diffusion_operators 73 '^RELAM_PASS=73$' "${flags[@]}"
    check_suite silicon_mirror_diffusion 49 '^SILICON_PASS=49$' "${flags[@]}"
    printf '%s: 420/420 exact-rational checks PASS\n' "$mode"
    output=$(python3 "${flags[@]}" studies/householder_padic_thermalgauge_tweedie_car16/verify_householder_padic_thermalgauge_tweedie.py)
    grep -Eq '^  "verdict": "PASS"$' <<< "$output"
    grep -Eq '^  "checks_passed": "6/6",$' <<< "$output"
    grep -Eq '^  "traps_caught": "6/6",$' <<< "$output"
    printf '%s: householder_padic_thermalgauge_tweedie_car16 6/6 checks, 6/6 traps PASS\n' "$mode"
done

export OMP_DYNAMIC=false
export OMP_WAIT_POLICY=PASSIVE
make -C cpp20/stage1_dssc test
