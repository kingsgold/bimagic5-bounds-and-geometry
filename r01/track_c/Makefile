CXX := g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra

TARGETS := skew_exact inv4_exact inv5_exact sa_basin_v2 refine_22

.PHONY: all bases clean

all: $(TARGETS)

bases: bases.hpp

bases.hpp: extract_bases.py
	python3 extract_bases.py

skew_exact: skew_exact.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

inv4_exact: inv4_exact.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

inv5_exact: inv5_exact.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

sa_basin_v2: sa_basin_v2.cpp bases.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

refine_22: refine_22.cpp bases.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGETS)
