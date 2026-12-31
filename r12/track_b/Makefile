CXX := g++
CXXFLAGS := -O3 -march=native -fno-exceptions -std=c++20 -Wall -Wextra

all: mod5_exact_v12

mod5_exact_v12: mod5_exact_v12.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	OMP_NUM_THREADS=1 ./mod5_exact_v12 --self-test

clean:
	rm -f mod5_exact_v12
