NVCC = nvcc
# -arch=native works on CUDA 11.5+. For older nvcc, replace with sm_75 / sm_80 / sm_86 etc.
NVCCFLAGS = -O3 -std=c++17 -arch=native
NVCCFLAGS_O0 = -O0 -std=c++17 -arch=native
SRCS = src/main.cu src/matmul_cpu.cpp src/matmul_gpu.cu src/utils.cpp

matmul: $(SRCS)
	$(NVCC) $(NVCCFLAGS) $^ -o matmul

# Compiler-flag ablation (Table 8): unoptimized build of the same sources.
matmul_O0: $(SRCS)
	$(NVCC) $(NVCCFLAGS_O0) $^ -o matmul_O0

# Standalone D2D bandwidth probe.
bench_bw: src/bench_bandwidth.cu
	$(NVCC) $(NVCCFLAGS) $^ -o bench_bw

# Out-of-scope micro-architecture exploration (Tensor Core / register tiling /
# double buffering / stream overlap). Links the baseline launch_tiled/run_warmup
# from matmul_gpu.cu; main.cu is excluded so there is no main() clash.
NVCCFLAGS_microarch = -O3 -std=c++17 -arch=native
microarch_SRCS = src/main_microarch.cu src/matmul_cpu.cpp src/matmul_gpu.cu src/matmul_advanced.cu src/utils.cpp

matmul_microarch: $(microarch_SRCS)
	$(NVCC) $(NVCCFLAGS_microarch) $^ -o matmul_microarch -lcublas

run-microarch: matmul_microarch
	mkdir -p results
	./matmul_microarch

plot-microarch:
	python scripts/plot_microarch.py results/results_microarch.csv report/figs

run: matmul
	mkdir -p results
	./matmul

# 3-run robustness pass for Table 7 (run-to-run CoV).
run3: matmul
	mkdir -p results
	for i in 1 2 3; do \
	  ./matmul && cp results/results.csv results/results_run$$i.csv; \
	done
	python scripts/analyze_stats.py results/results_run1.csv results/results_run2.csv results/results_run3.csv

# Heavy-statistics mode (BIG_STATS=1 enables 100-run measurement for N∈{1024,2048}).
bench: matmul
	mkdir -p results
	BIG_STATS=1 ./matmul

plot:
	python scripts/plot.py results/results.csv report/figs

# Distribution / GESD-outlier charts (chart7~9) from raw per-run samples.
plot-dist:
	python scripts/plot_dist.py results/results.csv results/samples.csv report/figs

# Submission packaging: make zip SID=20210000 NAME=홍길동
SID ?= 학번
NAME ?= 이름
zip: matmul
	@test -f report/report.pdf || (echo "report/report.pdf 가 없습니다" && exit 1)
	zip -r "[GPU_A2]_$(SID)_$(NAME).zip" src/ scripts/ report/report.pdf Makefile README.md

clean:
	rm -f matmul matmul_O0 bench_bw matmul_microarch

.PHONY: run run3 bench plot plot-dist zip clean run-microarch plot-microarch
