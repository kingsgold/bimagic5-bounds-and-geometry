CXX := g++
CXXFLAGS := -O3 -march=native -fno-exceptions -std=c++20 -Wall -Wextra

all: mod5_exact_v10

mod5_exact_v10: mod5_exact_v10.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	./mod5_exact_v10 --self-test

clean:
	rm -f mod5_exact_v10
