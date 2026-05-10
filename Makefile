# ──────────────────────────────────────────────────────────────────
#  Makefile — Advanced Parallel Grid Processing with MPI
#  Fayoum University  –  Parallel Computing 2026
# ──────────────────────────────────────────────────────────────────

CXX      = mpicxx
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra
TARGET   = parallel_grid

SRCS = main.cpp \
       heat_diffusion.cpp \
       matrix_mult.cpp \
       ring_comm.cpp \
       deadlock_demo.cpp \
       utils.cpp

OBJS = $(SRCS:.cpp=.o)

# ── Default target ────────────────────────────────────────────────
all: data_dir $(TARGET)

data_dir:
	mkdir -p data

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# ── Convenience run targets ───────────────────────────────────────
# Run full benchmark with different process counts
run2: $(TARGET)
	mpirun -np 2 ./$(TARGET) 6

run4: $(TARGET)
	mpirun -np 4 ./$(TARGET) 6

run8: $(TARGET)
	mpirun -np 8 ./$(TARGET) 6

# Run individual algorithms
heat: $(TARGET)
	mpirun -np 4 ./$(TARGET) 1

matmul: $(TARGET)
	mpirun -np 4 ./$(TARGET) 2

matmul_big: $(TARGET)
	mpirun -np 4 ./$(TARGET) 3

ring: $(TARGET)
	mpirun -np 4 ./$(TARGET) 4

deadlock: $(TARGET)
	mpirun -np 4 ./$(TARGET) 5

# ── Performance benchmark (varies process count) ──────────────────
benchmark: $(TARGET)
	@echo ""
	@echo "=========================================="
	@echo "  PERFORMANCE BENCHMARK"
	@echo "=========================================="
	@echo ""
	@echo "--- 2 processes ---"
	mpirun -np 2 ./$(TARGET) 6
	@echo ""
	@echo "--- 4 processes ---"
	mpirun -np 4 ./$(TARGET) 6
	@echo ""
	@echo "--- 8 processes ---"
	mpirun -np 8 ./$(TARGET) 6

# ── Generate big data files ───────────────────────────────────────
gendata:
	python3 generate_data.py

# ── Clean ─────────────────────────────────────────────────────────
clean:
	rm -f $(OBJS) $(TARGET)

distclean: clean
	rm -rf data/

.PHONY: all data_dir run2 run4 run8 heat matmul matmul_big ring \
        deadlock benchmark gendata clean distclean
