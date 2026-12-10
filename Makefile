CXX      ?= g++
ARCH     ?= native
CXXFLAGS ?= -std=c++17 -O3 -march=$(ARCH) -fopenmp
TRAINFLAGS = -mtune=$(ARCH) -ffast-math -fno-math-errno
SRC      = src

all: tokenization train generate

tokenization: $(SRC)/tokenization.cpp $(SRC)/tokenizer.h
	$(CXX) $(CXXFLAGS) $< -o $@

train: $(SRC)/train.cpp $(SRC)/tokenizer.h $(SRC)/model.h
	$(CXX) $(CXXFLAGS) $(TRAINFLAGS) $< -o $@ -lopenblas

generate: $(SRC)/generate.cpp $(SRC)/tokenizer.h $(SRC)/model.h
	$(CXX) $(CXXFLAGS) -mtune=$(ARCH) $< -o $@ -lopenblas

clean:
	rm -f tokenization train generate

.PHONY: all clean
