CXX = g++
CXXFLAGS = -std=c++20 -O3 -march=native -fopenmp -ffp-contract=off -Wall -Wextra -Werror

.PHONY: all test clean
all: dssc_stage2_neural

dssc_stage2_neural: dssc_stage2_neural.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: dssc_stage2_neural
	python3 -I -B verify_stage2_neural.py --run --r4

clean:
	rm -f dssc_stage2_neural run[12].json run[12].splits run[12].timing.json run[12].log stage2_audit_results.json r4_out_[ABC].txt r4_sha256.txt
