CXX := g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra

TARGETS := semi_harvest semi_general_sa v0_repair semi_exact_all

.PHONY: all clean bases

all: $(TARGETS)

bases: bases_r02.hpp

bases_r02.hpp: extract_bases_r02.py
	python3 extract_bases_r02.py

semi_harvest: semi_harvest.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

semi_general_sa: semi_general_sa.cpp bases_r02.hpp transversals.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

v0_repair: v0_repair.cpp bases_r02.hpp transversals.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

semi_exact_all: semi_exact_all.cpp transversals.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGETS)
