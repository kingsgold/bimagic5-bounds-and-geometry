CXX := g++
CXXFLAGS := -O3 -march=native -std=c++20 -Wall -Wextra

all: mod5_exact_v5 hunt_23_v2

mod5_exact_v5: mod5_exact_v5.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

hunt_23_v2: hunt_23_v2.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	./mod5_exact_v5 --self-test
	./hunt_23_v2 --self-test

clean:
	rm -f mod5_exact_v5 hunt_23_v2
