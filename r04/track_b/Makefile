CXX := g++
CXXFLAGS := -O3 -march=native -std=c++20 -Wall -Wextra

all: mod5_exact_v4 hunt_23_fast

mod5_exact_v4: mod5_exact_v4.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

hunt_23_fast: hunt_23_fast.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	./mod5_exact_v4 --self-test
	./hunt_23_fast --self-test

clean:
	rm -f mod5_exact_v4 hunt_23_fast
