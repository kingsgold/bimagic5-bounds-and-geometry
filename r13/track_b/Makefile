CXX := g++
CXXFLAGS := -O3 -march=native -fno-exceptions -std=c++20 -Wall -Wextra

all: mod5_exact_v13

mod5_exact_v13: mod5_exact_v13.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	OMP_NUM_THREADS=1 ./mod5_exact_v13 --self-test

clean:
	rm -f mod5_exact_v13
