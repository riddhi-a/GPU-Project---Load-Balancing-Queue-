

NVCC = nvcc
FLAGS = --std=c++11 -rdc=true -arch=sm_70
OBJS =

all: lcrq msq faaray dcbo_lcrq dcbo_msq dcbo_faaray dcbo_lcrq_v2 bfs

lcrq: lcrq.cu
	$(NVCC) $(FLAGS) -o $@ $<

msq: msq.cu
	$(NVCC) $(FLAGS) -o $@ $<

faaray: faaray.cu
	$(NVCC) $(FLAGS) -o $@ $<

dcbo_lcrq: dcbo_lcrq.cu lcrq.cu
	$(NVCC) $(FLAGS) -o $@ $^

dcbo_msq: dcbo_msq.cu msq.cu
	$(NVCC) $(FLAGS) -o $@ $^

dcbo_faaray: dcbo_faaray.cu faaray.cu
	$(NVCC) $(FLAGS) -o $@ $^

dcbo_lcrq_v2: dcbo_lcrq_v2.cu lcrq.cu
	$(NVCC) $(FLAGS) -o $@ $^

bfs: bfs.cu
	$(NVCC) $(FLAGS) -o $@ $<

clean:
	rm -f lcrq msq faaray \
	      dcbo_lcrq dcbo_msq dcbo_faaray dcbo_lcrq_v2 bfs

