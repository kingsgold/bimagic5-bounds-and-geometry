CXX := g++
CXXFLAGS := -O3 -march=native -std=c++20 -Wall -Wextra

all: mod5_exact_v7

mod5_exact_v7: mod5_exact_v7.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	./mod5_exact_v7 --self-test

clean:
	rm -f mod5_exact_v7
