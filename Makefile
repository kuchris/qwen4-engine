TK := $(HOME)/git/qwen4-engine/.cuda-tk
NVCC := $(TK)/bin/nvcc
CXX_HOST := $(TK)/bin/x86_64-conda-linux-gnu-g++
CUDA_INC := $(TK)/targets/x86_64-linux/include
CUDA_LIB := $(TK)/targets/x86_64-linux/lib

NVCC_FLAGS := -arch=sm_89 -O3 -std=c++20 --use_fast_math \
	-ccbin $(CXX_HOST) \
	-I$(CUDA_INC) -Isrc \
	-Xcompiler "-O3,-fopenmp,-march=native,-mavx2,-mfma,-mf16c,-mavxvnni,-Wall,-Wno-sign-compare,-Wno-unused-function" \
	-L$(CUDA_LIB) -Xlinker -rpath,$(CUDA_LIB)

LIBS := -lcudart -lcublas -lcublasLt -lpthread -lgomp

TARGET := qwen4-engine

all: $(TARGET)

$(TARGET): src/main.cu src/gguf.hpp src/tokenizer.hpp src/quants.cuh src/fp8_gemm.cuh src/kernels.cuh src/expert_cache.cuh src/cpu_moe.hpp src/qwen4.cuh src/server.hpp
	$(NVCC) $(NVCC_FLAGS) src/main.cu -o $(TARGET) $(LIBS)

test_gguf: src/test_gguf.cpp src/gguf.hpp src/tokenizer.hpp
	$(CXX_HOST) -O3 -std=c++20 -Isrc src/test_gguf.cpp -o test_gguf

clean:
	rm -f $(TARGET) test_gguf
