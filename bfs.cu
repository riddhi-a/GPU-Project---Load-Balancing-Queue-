#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <curand_kernel.h>
#include <time.h>

#define NUM_SUBQUEUES 5
#define D_CHOICES 2
#define BLOCK_SIZE 128
#define R 1024
#define EMPTY 0xFFFFFFFF
#define CUDA_CHECK(call) { \
    cudaError_t e = call; \
    if (e != cudaSuccess) { \
        printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(EXIT_FAILURE); \
    } \
}
struct alignas(8) lcrq_cell_t {
    uint64_t data;
};

struct lcrq_crq_t {
    lcrq_cell_t buffer[R];
    uint64_t head;
    uint64_t tail;
    int closed;
    lcrq_crq_t* next;
};

struct lcrq_queue_t {
    lcrq_crq_t* head;
    lcrq_crq_t* tail;
    unsigned int enq_count;
    unsigned int deq_count;
};

// CSR Graph Structure (device-only)
struct DeviceGraphCSR {
    int* d_offsets;
    int* d_adjacency;
    int* d_degrees;
    int num_vertices;
    int num_edges;
};
__device__ int* g_global_array;  
__device__ int* g_visited; 
__device__ int global_counter=0;
__device__ int* d_process_ptr;

typedef struct {
    lcrq_queue_t** subqueues;
    int* enq_counts;
    int* prefix_sum;
    lcrq_crq_t* crq_pool;
    int* crq_alloc_idx;
} DCBO_LCRQ;

__device__ DCBO_LCRQ* ptrnew; 
__global__ void init_global_array(int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < N && j < N) {
        int idx = i * N + j;
        g_global_array[idx] = -1;
    }
}
__host__ __device__ inline uint64_t pack_cell(uint32_t epoch, uint32_t value) {
    return ((uint64_t)epoch << 32) | value;
}
__host__ __device__ inline uint32_t get_epoch(uint64_t cell) { return cell >> 32; }
__host__ __device__ inline uint32_t get_value(uint64_t cell) { return cell & 0xFFFFFFFF; }

__host__ __device__ void lcrq_crq_init(lcrq_crq_t* crq) {
    for (int i = 0; i < R; i++)
        crq->buffer[i].data = pack_cell(1, EMPTY);
    crq->head = R;
    crq->tail = R;
    crq->closed = 0;
    crq->next = nullptr;
}
__device__ void lcrq_queue_init(lcrq_queue_t* queue, lcrq_crq_t* crq) {
    lcrq_crq_init(crq);
    queue->head = crq;
    queue->tail = crq;
    queue->enq_count = 0;
    queue->deq_count = 0;
}
__global__ void lcrq_crq_pool_init_kernel(lcrq_crq_t* crq_pool) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < NUM_SUBQUEUES)
        lcrq_crq_init(&crq_pool[i]);
}
__global__ void init_visited(int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        g_visited[idx] = 0;
    }
}
__device__ void device_print_lcrq_fifo(lcrq_queue_t* queue, lcrq_crq_t* crq_pool) {
    printf("[Device LCRQ FIFO Print]\n");
    lcrq_crq_t* crq = queue->head;
    int total=0;
    while (crq != nullptr) {
        uint64_t head = crq->head;
        uint64_t tail = crq->tail;
        for (uint64_t idx = head; idx < tail; ++idx) {
            int slot = idx % R;
            uint32_t cycle = idx / R;
            uint64_t cell = crq->buffer[slot].data;
            uint32_t epoch = get_epoch(cell);
            int value = (int)get_value(cell);
            if (value != (int)EMPTY && epoch == cycle) {
                total++;
            }
        }
        crq = crq->next;
    }
    printf("Total elements: %d\n", total);
}
__global__ void debug_all_lcrqs(lcrq_queue_t** subqueues, lcrq_crq_t* crq_pool) {
    for(int i = 0; i < NUM_SUBQUEUES; i++) {
        printf("Subqueue %d:\n", i);
        device_print_lcrq_fifo(subqueues[i], crq_pool);
    }
}
__global__ void write_neighbors_kernel(int* adj_list, int offset, int start_idx, int degree) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < degree) {
        int neighbor = adj_list[start_idx + tid];
        g_global_array[offset + tid] = neighbor;
        //printf("g_global_array[%d] = %d\n",offset + tid,neighbor);
    }
}

__global__ void print_graph(DeviceGraphCSR* graph) {
    printf("[Device Graph CSR]\n");
    printf("Vertices: %d, Edges: %d\n", graph->num_vertices, graph->num_edges);
    
    for(int v = 0; v < graph->num_vertices; v++) {
        int start = graph->d_offsets[v];
        int end = graph->d_offsets[v+1];
        
        printf("Vertex %d (degree %d): ", v, end-start);
        for(int i = start; i < end; i++) {
            printf("%d ", graph->d_adjacency[i]);
        }
        printf("\n");
    }
}
__device__ inline bool mark_visited(int value) {
    int old = atomicCAS(&g_visited[value], 0, 1);
    if(old==0)
    {
    atomicAdd(d_process_ptr, 1);
    }
    return (old == 0);
}

__device__ void process_node(int node, const DeviceGraphCSR* graph) {
    int start = graph->d_offsets[node];
    int end = graph->d_offsets[node + 1];
    int degree = end - start;
    if (degree == 0) return;
    int offset = atomicAdd(&global_counter, degree); 
    int blockSize = 32;
    int numBlocks = (degree + blockSize - 1) / blockSize;
    write_neighbors_kernel<<<numBlocks, blockSize>>>(graph->d_adjacency, offset, start, degree);
}

__device__ bool lcrq_crq_enqueue(lcrq_crq_t* crq, int value) {
    while (true) {
        uint64_t t = atomicAdd((unsigned long long*)&crq->tail, 1ULL);
        if (crq->closed) return false;
        uint32_t cycle = t / R;
        int idx = t % R;
        uint64_t expected = pack_cell(cycle, EMPTY);
        uint64_t old = atomicCAS((unsigned long long*)&crq->buffer[idx].data, expected, pack_cell(cycle, value));
        if (old == expected) {//printf("%d has been enqed\n", crq->buffer[idx].data);
           
            return true;}
        if (t + 1 - crq->head >= R) {
            crq->closed = 1;
            return false;
        }
    }
}

__device__ bool lcrq_crq_dequeue(const DeviceGraphCSR* graph,lcrq_crq_t* crq, int* result) {
    while (true) {
        uint64_t h = atomicAdd((unsigned long long*)&crq->head, 1ULL);
        uint32_t cycle = h / R;
        int idx = h % R;
        uint64_t cell = crq->buffer[idx].data;
        uint32_t cell_epoch = get_epoch(cell);
        int cell_value = (int)get_value(cell);
        if (cell_epoch == cycle && cell_value != (int)EMPTY) {
            uint64_t expected = pack_cell(cycle, cell_value);
            uint64_t desired = pack_cell(cycle + 1, EMPTY);
            if (atomicCAS((unsigned long long*)&crq->buffer[idx].data, expected, desired) == expected) {
                *result = cell_value;
                // printf("%d has been dequeued\n", cell_value);
                process_node(cell_value,graph);

                //atomicAdd(d_process_ptr, -1);
                //{printf("In deq Process: %d\n", process);}
                return true;
            }
        } else if (cell_epoch < cycle) {
            uint64_t expected = pack_cell(cell_epoch, cell_value);
            uint64_t desired = pack_cell(cycle, cell_value);
            atomicCAS((unsigned long long*)&crq->buffer[idx].data, expected, desired);
        }
        if (crq->tail <= h + 1) return false;
    }
}

__device__ bool lcrq_enqueue(lcrq_queue_t* queue, int value, lcrq_crq_t* crq_pool, int* crq_alloc_idx) {
    if (!mark_visited(value)) return false;
    while (true) {
        lcrq_crq_t* tail = queue->tail;

        if (lcrq_crq_enqueue(tail, value)) {
            atomicAdd(&queue->enq_count, 1);
         

            return true;

        }
        if (tail->next == nullptr) {
            int idx = atomicAdd(crq_alloc_idx, 0);
            lcrq_crq_t* new_crq = &crq_pool[idx];
            if (atomicCAS((unsigned long long*)&tail->next, (unsigned long long)nullptr, (unsigned long long)new_crq) == (unsigned long long)nullptr) {
                atomicCAS((unsigned long long*)&queue->tail, (unsigned long long)tail, (unsigned long long)new_crq);
                atomicAdd(crq_alloc_idx, 1);
            }
        } else {
            atomicCAS((unsigned long long*)&queue->tail, (unsigned long long)tail, (unsigned long long)tail->next);
        }
    }
}

__device__ bool lcrq_dequeue(const DeviceGraphCSR* graph,lcrq_queue_t* queue, int* result) {
    while (true) {
        lcrq_crq_t* head = queue->head;
        if (lcrq_crq_dequeue(graph,head, result)) {
            atomicAdd(&queue->deq_count, 1); 
            return true;
        }
        if (head->next == nullptr) return false;
        atomicCAS((unsigned long long*)&queue->head, (unsigned long long)head, (unsigned long long)head->next);
    }
}

__global__ void lcrq_enqueue_kernel(lcrq_queue_t* queue, int* values, int n, lcrq_crq_t* crq_pool, int* crq_alloc_idx, int r) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < n) {lcrq_enqueue(queue, values[tid + r], crq_pool, crq_alloc_idx);
  }
}

__global__ void lcrq_dequeue_kernel(const DeviceGraphCSR* graph,lcrq_queue_t** subqueues, lcrq_queue_t* queue, int* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int val;
        if (lcrq_dequeue(graph,queue, &val)) out[tid] = val;
        else {
            for(int i=0;i<NUM_SUBQUEUES;i++){
                if(lcrq_dequeue(graph,subqueues[i], &val)){
                    out[tid]=val;
                    printf("%d has been dequeued\n", val);
                    return;
                }
            }
            out[tid]=-1;
        }
    }
}



__global__ void kernel_print_lcrq_fifo(lcrq_queue_t* queue, lcrq_crq_t* crq_pool) {
    if (threadIdx.x == 0 && blockIdx.x == 0) device_print_lcrq_fifo(queue, crq_pool);
}



void dcbo_lcrq_init(DCBO_LCRQ* dcbq) {
    lcrq_queue_t* h_subqueues[NUM_SUBQUEUES];
    lcrq_crq_t* d_crq_pool;
    int* d_crq_alloc_idx;

    cudaMalloc(&d_crq_pool, NUM_SUBQUEUES * sizeof(lcrq_crq_t));
    int block_size = 128;
    int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
    lcrq_crq_pool_init_kernel<<<num_blocks, block_size>>>(d_crq_pool);
    cudaDeviceSynchronize();

    for (int i = 0; i < NUM_SUBQUEUES; i++) {
        lcrq_queue_t* d_queue;
        cudaMalloc(&d_queue, sizeof(lcrq_queue_t));
        lcrq_queue_t temp;
        temp.head = &d_crq_pool[i];
        temp.tail = &d_crq_pool[i];
        temp.enq_count = 0;
        temp.deq_count = 0;
        cudaMemcpy(d_queue, &temp, sizeof(lcrq_queue_t), cudaMemcpyHostToDevice);
        h_subqueues[i] = d_queue;
    }
    cudaMalloc(&dcbq->subqueues, NUM_SUBQUEUES * sizeof(lcrq_queue_t*));
    cudaMemcpy(dcbq->subqueues, h_subqueues, NUM_SUBQUEUES * sizeof(lcrq_queue_t*), cudaMemcpyHostToDevice);

    cudaMalloc(&dcbq->enq_counts, NUM_SUBQUEUES * sizeof(int));
    cudaMemset(dcbq->enq_counts, 0, NUM_SUBQUEUES * sizeof(int));
    cudaMalloc(&dcbq->prefix_sum, (NUM_SUBQUEUES + 1) * sizeof(int));
    cudaMalloc(&dcbq->crq_pool, NUM_SUBQUEUES * sizeof(lcrq_crq_t));
    cudaMemcpy(dcbq->crq_pool, d_crq_pool, NUM_SUBQUEUES * sizeof(lcrq_crq_t), cudaMemcpyDeviceToDevice);
    cudaMalloc(&dcbq->crq_alloc_idx, sizeof(int));
    int h_crq_alloc_idx = NUM_SUBQUEUES;
    cudaMemcpy(dcbq->crq_alloc_idx, &h_crq_alloc_idx, sizeof(int), cudaMemcpyHostToDevice);
}

__global__ void dCBO_enqueue_phase1_lcrq(lcrq_queue_t** subqueues, int N, int* enq_counts, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    curandState_t state;
    curand_init(seed, idx, 0, &state);
    int min_count = INT_MAX;
    int selected = -1;
    for(int i = 0; i < D_CHOICES; i++) {
        int candidate = curand(&state) % NUM_SUBQUEUES;
        int count = atomicAdd(&subqueues[candidate]->enq_count, 0);
        if(count < min_count) {
            min_count = count;
            selected = candidate;
        }
    }
    if(selected != -1) {
        atomicAdd(&enq_counts[selected], 1);
    }
}

__global__ void dCBO_dequeue_phase1_lcrq(lcrq_queue_t** subqueues, int N, int* enq_counts, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    curandState_t state;
    curand_init(seed, idx, 0, &state);
    int min_count = INT_MAX;
    int selected = -1;
    for(int i = 0; i < D_CHOICES; i++) {
        int candidate = curand(&state) % NUM_SUBQUEUES;
        int count = atomicAdd(&subqueues[candidate]->deq_count, 0);
        if(count < min_count) {
            min_count = count;
            selected = candidate;
        }
    }
    if(selected != -1) {
        atomicAdd(&enq_counts[selected], 1);
    }
}

__device__ int WORK;

__global__ void print_enq_counts(lcrq_queue_t** subqueues, int num_subqueues) {
    int subq_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (subq_id < num_subqueues) {
        atomicAdd(&WORK, subqueues[subq_id]->enq_count);
    }
    __syncthreads();
}

__global__ void dCBO_enqueue_phase2_lcrq(lcrq_queue_t** subqueues, int* batch, int* prefixsum, int N, lcrq_crq_t* crq_pool, int* crq_alloc_idx) {
    int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    int start = prefixsum[subq_id];
    int end = (subq_id != NUM_SUBQUEUES - 1) ? prefixsum[subq_id + 1] : N;
    int n = end - start;
    int block_size = 128;
    int num_blocks = (n + block_size - 1) / block_size;
    if (n <= 0) return;

    lcrq_enqueue_kernel<<<num_blocks, block_size>>>(subqueues[subq_id], batch, n, crq_pool, crq_alloc_idx, start);
    //printf("\n\n\n_______________\n");
    //printf("%d crq count\n", subqueues[subq_id]->enq_count - subqueues[subq_id]->deq_count);
    if(subq_id==0)print_enq_counts<<<num_blocks, block_size>>>(subqueues, NUM_SUBQUEUES);
}



__global__ void print_enq_counts_and_prefix_sum(const int* enq_counts, const int* prefix_sum, int size) {
    printf("enq_counts:\n");
    for (int i = 0; i < size; ++i) {
        printf("enq_counts[%d] = %d\n", i, enq_counts[i]);
    }
    printf("\nprefix_sum:\n");
    for (int i = 0; i <= size; ++i) {
        printf("prefix_sum[%d] = %d\n", i, prefix_sum[i]);
    }
}

__global__ void sum_enq_counts_kernel(DCBO_LCRQ* dcbq) {
    __shared__ int local_sum;
    if (threadIdx.x == 0) {
        local_sum=0;
        for(int i=0;i<NUM_SUBQUEUES;i++){
            atomicAdd(&local_sum, ((dcbq->subqueues[i]->enq_count-dcbq->subqueues[i]->deq_count)));   
        }
        //printf("Sum here: %d\n",local_sum);
    }
}

__global__ void reset_enq_counts_kernel(DCBO_LCRQ* dcbq) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < NUM_SUBQUEUES) {
        dcbq->enq_counts[idx] = 0;
    }
}

__global__ void prefixSum(int *a){
    int tid = threadIdx.x; int tmpId = tid;
    int idx = 0;
    if (tid < NUM_SUBQUEUES) {
        for (int off = 1; off < NUM_SUBQUEUES; off *= 2) {
            int bit = tmpId & 1;
            tmpId = tmpId >> 1;
            if (bit){
                int step = tid / off;
                a[tid+1] += a[step * off + ((1<<idx) & (1<<idx + 1)) ];
            }
            idx += 1;
            __syncthreads();
            a[0]=0;
        }
    }
}

__global__ void dcbq_enqueue_lcrq(DCBO_LCRQ* dcbq, int N) {
    unsigned long seed =clock64();
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    reset_enq_counts_kernel<<<blocks, BLOCK_SIZE>>>(dcbq);
    dCBO_enqueue_phase1_lcrq<<<blocks, BLOCK_SIZE>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    prefixSum<<<1,NUM_SUBQUEUES>>>(dcbq->enq_counts);
    int block_size = 32;
    int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
    dCBO_enqueue_phase2_lcrq<<<1,NUM_SUBQUEUES>>>(dcbq->subqueues, g_global_array, dcbq->enq_counts, N, dcbq->crq_pool, dcbq->crq_alloc_idx);
}

__global__ void dCBO_dequeue_phase2_lcrq(const DeviceGraphCSR* graph,lcrq_queue_t** subqueues, int* prefix_sum, int N, int* result) {
    int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (subq_id >= NUM_SUBQUEUES) return;
    int start = prefix_sum[subq_id];
    int end = (subq_id != NUM_SUBQUEUES - 1) ? prefix_sum[subq_id + 1] : N;
    int n = end - start;
    if (n <= 0) return;
    int block_size = 128;
    int num_blocks = (n + block_size - 1) / block_size;
    lcrq_dequeue_kernel<<<num_blocks, block_size>>>(graph,subqueues, subqueues[subq_id], &result[start] ,n);
}

__device__ void dcbq_dequeue_lcrq(const DeviceGraphCSR* graph,DCBO_LCRQ* dcbq, int N,int* result) {
    unsigned long seed =clock64();
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    reset_enq_counts_kernel<<<blocks, BLOCK_SIZE>>>(dcbq);
    dCBO_dequeue_phase1_lcrq<<<blocks, BLOCK_SIZE>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    prefixSum<<<1,NUM_SUBQUEUES>>>(dcbq->enq_counts);
    
    dCBO_dequeue_phase2_lcrq<<<1,NUM_SUBQUEUES>>>(graph,dcbq->subqueues, dcbq->prefix_sum, N, result);
}

__global__ void dcbq_dequeue_lcrq_iter(const DeviceGraphCSR* graph, DCBO_LCRQ* dcbq, int N,int* result){
   __shared__ int local_sum;
    if (threadIdx.x == 0) {
         local_sum = 0;
        for(int i=0;i<NUM_SUBQUEUES;i++){
            atomicAdd(&local_sum, (dcbq->subqueues[i]->enq_count - dcbq->subqueues[i]->deq_count));   
        }
        //printf("Sum here: %d\n",local_sum);
    }
    dcbq_dequeue_lcrq(graph,dcbq, local_sum,result);
    //debug_all_lcrqs<<<1,1>>>(dcbq->subqueues, dcbq->crq_pool);
} 

__global__ void first_el(DeviceGraphCSR* graph,DCBO_LCRQ* dcbq){
    lcrq_enqueue(dcbq->subqueues[0], 0, dcbq->crq_pool, dcbq->crq_alloc_idx); 
    atomicExch(&g_visited[0], 1);
    global_counter++;
}
__global__ void  printvis(int n)
{
    int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    if(subq_id<n)
    printf("%d %d \n",subq_id,g_visited[subq_id]);
    //printf("%d \n",*d_process_ptr);
}

__global__ void pr(DCBO_LCRQ* dcbq){
    int block_size = 128;
        int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
        lcrq_crq_pool_init_kernel<<<num_blocks, block_size>>>(dcbq->crq_pool);
    for(int i=0;i<5;i++){
        printf("g_global_array[%d]: %d ", i,g_global_array[i]);
    }
    printf("\n");
}

    __global__ void printq(DCBO_LCRQ* dcbq){
        debug_all_lcrqs<<<1,1>>>(dcbq->subqueues, dcbq->crq_pool);
    }

void bfs(DeviceGraphCSR* graph,DCBO_LCRQ* dcbq, int n)
{
    int* d_process;
    cudaMalloc(&d_process, sizeof(int));
     int init = 0;
     cudaMemcpy(d_process, &init, sizeof(int), cudaMemcpyHostToDevice);
     cudaMemcpyToSymbol(d_process_ptr, &d_process, sizeof(int*));
    first_el<<<1,1>>>(graph, dcbq);
    int val;
    int x = 0;
    int c=0;
    printvis<<<1,n>>>(n);
    while (x!=(n)) {

        // c++; if(c>2)break;
        //printf("Iter bfs\n");
        int gc;
        cudaMemcpyFromSymbol(&gc, global_counter, sizeof(int), 0, cudaMemcpyDeviceToHost);
        //printf("gc is %d\n", gc);
        int* res;
        CUDA_CHECK(cudaMalloc(&res, gc*sizeof(int)));
        
        int zero = 0;
        cudaMemcpyToSymbol(global_counter, &zero, sizeof(int));
        
        dcbq_dequeue_lcrq_iter<<<1,1>>>(graph,dcbq,gc,res);
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaDeviceSynchronize());
        //pr<<<1,1>>>(dcbq);
        CUDA_CHECK(cudaDeviceSynchronize());

        //read y
        int y;
        cudaMemcpyFromSymbol(&y, global_counter, sizeof(int), 0, cudaMemcpyDeviceToHost);
        

        dcbq_enqueue_lcrq<<<1,1>>>(dcbq,  y);
        CUDA_CHECK(cudaDeviceSynchronize());
        printvis<<<1,n>>>(n);
        //printf("after enq:: \n");
        //printq<<<1,1>>>(dcbq);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        // pr<<<1,1>>>();
        CUDA_CHECK(cudaDeviceSynchronize());

        init_global_array<<<1,n*n>>>(n*n);
        CUDA_CHECK(cudaDeviceSynchronize());
        
        cudaMemcpy(&x, d_process, sizeof(int), cudaMemcpyDeviceToHost);

    //printf("processcpu: %d\n", x);
        
    }
}

void init_graph_gpu(DeviceGraphCSR* d_graph, int N, const int* h_edges, int num_edges) {
    
    int* degrees = new int[N]();
    int* offsets = new int[N+1]();
    int* adjacency = new int[num_edges*2](); 

    for (int i = 0; i < num_edges; i++) {
        int u = h_edges[2*i];
        int v = h_edges[2*i+1];
        degrees[u]++;
        degrees[v]++; 
    }

    for (int i = 0; i < N; i++) {
        offsets[i+1] = offsets[i] + degrees[i];
    }

    int* counter = new int[N]();
    for (int i = 0; i < num_edges; i++) {
        int u = h_edges[2*i];
        int v = h_edges[2*i+1];
        
        adjacency[offsets[u] + counter[u]++] = v;
        adjacency[offsets[v] + counter[v]++] = u;
    }

    int *d_offsets, *d_adjacency, *d_degrees;
    CUDA_CHECK(cudaMalloc(&d_offsets, (N+1)*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_adjacency, 2*num_edges*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_degrees, N*sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_offsets, offsets, (N+1)*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_adjacency, adjacency, 2*num_edges*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_degrees, degrees, N*sizeof(int), cudaMemcpyHostToDevice));

    DeviceGraphCSR h_graph = {
        d_offsets,
        d_adjacency,
        d_degrees,
        N,
        num_edges 
    };

    CUDA_CHECK(cudaMemcpy(d_graph, &h_graph, sizeof(DeviceGraphCSR), cudaMemcpyHostToDevice));

    delete[] degrees;
    delete[] offsets;
    delete[] adjacency;
    delete[] counter;
}

int main() {
    int N = 4;
    int num_edges = 3;
    int edges[] = {0,1,1,2,2,3};
    DCBO_LCRQ h_dcbq;
    dcbo_lcrq_init(&h_dcbq);

    DCBO_LCRQ* d_dcbq;
    cudaMalloc(&d_dcbq, sizeof(DCBO_LCRQ));
    cudaMemcpy(d_dcbq, &h_dcbq, sizeof(DCBO_LCRQ), cudaMemcpyHostToDevice);

    // Allocate device graph struct
    DeviceGraphCSR* d_graph;
    CUDA_CHECK(cudaMalloc(&d_graph, sizeof(DeviceGraphCSR)));
    int* d_global_array;
    bool* d_visited;
    CUDA_CHECK(cudaMalloc(&d_global_array, N*N*sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_global_array, &d_global_array, sizeof(int*)));
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1)/block.x, (N + block.y - 1)/block.y);
    init_global_array<<<grid, block>>>(N);

    // Allocate visited array
    CUDA_CHECK(cudaMalloc(&d_visited, N*sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_visited, &d_visited, sizeof(int*)));
    init_visited<<<(N + 255)/256, 256>>>(N);

    CUDA_CHECK(cudaDeviceSynchronize());

    // Initialize graph directly on GPU
    init_graph_gpu(d_graph, N, edges, num_edges);

    // Print graph from device
    print_graph<<<1,1>>>(d_graph);
    CUDA_CHECK(cudaDeviceSynchronize());

    int* res;
    CUDA_CHECK(cudaMalloc(&res, N*sizeof(int)));
    bfs(d_graph, d_dcbq, N);
    CUDA_CHECK(cudaFree(d_graph));
    CUDA_CHECK(cudaFree(d_global_array));
    CUDA_CHECK(cudaFree(d_visited));

    return 0;
}
