PROJECTNAME = llama-app
OUTPUT_DIR = build

INCLUDES = -I/Users/mr.sup/llama.cpp/include -I/Users/mr.sup/llama.cpp/ggml/include
LIBS_DIR = -L/Users/mr.sup/llama.cpp/build/bin
LIBS = -lllama -lggml-base -lggml-cpu -lggml

SRC = $(wildcard src/*.cpp)

Default:
	clang++ -std=c++17 -o $(OUTPUT_DIR)/$(PROJECTNAME) $(SRC) $(INCLUDES) $(LIBS_DIR) $(LIBS)
		
