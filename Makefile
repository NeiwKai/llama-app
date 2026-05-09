PROJECTNAME = llama-app
OUTPUT_DIR = build

INCLUDES = -I/Users/mr.sup/llama.cpp/include -I/Users/mr.sup/llama.cpp/ggml/include -I/Users/mr.sup/cpr/include -I/Users/mr.sup/cpr/build/cpr_generated_includes -I./include
LIBS_DIR = -L/Users/mr.sup/llama.cpp/build/bin -L/Users/mr.sup/cpr/build/lib
LIBS = -lllama -lggml-base -lggml-cpu -lggml -lcpr

SRC = $(wildcard src/*.cpp)

Default:
	clang++ -std=c++17 -o $(OUTPUT_DIR)/$(PROJECTNAME) $(SRC) $(INCLUDES) $(LIBS_DIR) $(LIBS)
		
