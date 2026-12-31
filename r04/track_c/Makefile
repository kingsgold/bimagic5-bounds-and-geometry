CXX := g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra

all: tuple_perm_sa

tuple_perm_sa: tuple_perm_sa.cpp transversals.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f tuple_perm_sa
