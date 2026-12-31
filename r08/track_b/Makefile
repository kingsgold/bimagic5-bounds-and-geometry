CXX := g++
CXXFLAGS := -O3 -march=native -fno-exceptions -std=c++20 -Wall -Wextra

all: mod5_exact_v8

mod5_exact_v8: mod5_exact_v8.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	./mod5_exact_v8 --self-test

clean:
	rm -f mod5_exact_v8
