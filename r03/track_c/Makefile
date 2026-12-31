CXX := g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra

TARGETS := rich_s2_hunt cycle_tabu_search

.PHONY: all clean

all: $(TARGETS)

rich_s2_hunt: rich_s2_hunt.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

cycle_tabu_search: cycle_tabu_search.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGETS)
