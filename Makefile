CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -pedantic

all: cnn

cnn: main.cpp
	$(CXX) $(CXXFLAGS) main.cpp -o cnn

clean:
	rm -f cnn
