CXX = g++
CXXFLAGS = -std=c++20 -O3 -march=native -fopenmp -ffp-contract=off -Wall -Wextra -Werror

.PHONY: all test clean
all: dssc_stage1

dssc_stage1: dssc_stage1.cpp
	TMPDIR="$(CURDIR)" $(CXX) $(CXXFLAGS) $< -o $@

test:
	$(MAKE) clean
	$(MAKE) all
	python3 -I -B run_dssc_stage1.py
	python3 -I -B verify_dssc_stage1.py --seal
	python3 -I -B verify_dssc_stage1.py

clean:
	rm -f dssc_stage1 cpp20_A.bin cpp20_B1.bin cpp20_B2.bin pyref_A.bin pyref_B1.bin pyref_B2.bin
	rm -f cpp20_results.json pyref_results.json cpp20_science.json pyref_science.json
	rm -f cpp20_ablation_times.json pyref_ablation_times.json benchmark.json science_repeatability.json audit_results.json
	rm -f cpp20_science_*.log pyref_science_*.log cpp20_bench.log pyref_bench.log cpp20_serial.log roof_*.log
