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
#include<chrono>
using namespace std::chrono;

#define NUM_SUBQUEUES 64
#define D_CHOICES 2
#define BLOCK_SIZE 128
#define R 50000
# define NUM_CRQ 64
#define EMPTY 0xFFFFFFFF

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
    if (i < NUM_CRQ)
        lcrq_crq_init(&crq_pool[i]);
}

__device__ bool lcrq_crq_enqueue(lcrq_crq_t* crq, int value) {
    while (true) {
        uint64_t t = atomicAdd((unsigned long long*)&crq->tail, 1ULL);
        if (crq->closed) return false;
        uint32_t cycle = t / R;
        int idx = t % R;
        uint64_t expected = pack_cell(cycle, EMPTY);
        uint64_t old = atomicCAS((unsigned long long*)&crq->buffer[idx].data, expected, pack_cell(cycle, value));
        if (old == expected) return true;
        if (t + 1 - crq->head >= R) {
            crq->closed = 1;
            return false;
        }
    }
}
__device__ bool lcrq_crq_dequeue(lcrq_crq_t* crq, int* result) {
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
__device__ bool lcrq_dequeue(lcrq_queue_t* queue, int* result) {
    while (true) {
        lcrq_crq_t* head = queue->head;
        if (lcrq_crq_dequeue(head, result)) {
            atomicAdd(&queue->deq_count, 1); 
            return true;
        }
        if (head->next == nullptr) return false;
        atomicCAS((unsigned long long*)&queue->head, (unsigned long long)head, (unsigned long long)head->next);
    }
}
__global__ void lcrq_enqueue_kernel(lcrq_queue_t* queue, int* values, int n, lcrq_crq_t* crq_pool, int* crq_alloc_idx, int r) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) lcrq_enqueue(queue, values[tid + r], crq_pool, crq_alloc_idx);
}

__global__ void lcrq_dequeue_kernel(lcrq_queue_t** subqueues, lcrq_queue_t* queue, int* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int val;
        if (lcrq_dequeue(queue, &val)) out[tid] = val;
        else {
            
            for(int i=0;i<NUM_SUBQUEUES;i++){
                if(lcrq_dequeue(subqueues[i], &val)){out[tid]=val;
                    return;}
            }
            out[tid]=-1;

        }
    }
}
// Device print for LCRQ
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
                printf("%d ", value);
                total++;
            }
        }
        crq = crq->next;
    }
    printf("\n");
    printf("Total elements: %d\n", total);
}
__global__ void kernel_print_lcrq_fifo(lcrq_queue_t* queue, lcrq_crq_t* crq_pool) {
    if (threadIdx.x == 0 && blockIdx.x == 0) device_print_lcrq_fifo(queue, crq_pool);
}

typedef struct {
    lcrq_queue_t** subqueues;
    int* enq_counts;
    int* prefix_sum;
    lcrq_crq_t* crq_pool;
    int* crq_alloc_idx;
} DCBO_LCRQ;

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
// Phase 1: Assign to subqueues 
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
// Phase 2: Enqueue to each subqueue
__global__ void dCBO_enqueue_phase2_lcrq(
    lcrq_queue_t** subqueues, int* batch, int* prefix_sum, int N, lcrq_crq_t* crq_pool, int* crq_alloc_idx) {
    int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (subq_id >= NUM_SUBQUEUES) return;

    int start = prefix_sum[subq_id];
    int end = (subq_id != NUM_SUBQUEUES - 1) ? prefix_sum[subq_id + 1] : N;
    int n = end - start;
    if (n <= 0) return;
    int block_size = 128;
    int num_blocks = (n + block_size - 1) / block_size;

    // Launch enqueues for this subqueue
    lcrq_enqueue_kernel<<<num_blocks, block_size>>>(subqueues[subq_id], batch, n, crq_pool, crq_alloc_idx, start);
}
// Print all subqueues (sequentially)
__global__ void debug_all_lcrqs(lcrq_queue_t** subqueues, lcrq_crq_t* crq_pool) {
    for(int i = 0; i < NUM_SUBQUEUES; i++) {
        printf("Subqueue %d:\n", i);
        device_print_lcrq_fifo(subqueues[i], crq_pool);
    }
}
// Print enq_counts and prefix_sum sequentially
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
__global__ void sum_enq_counts_kernel(lcrq_queue_t** subqueues, int* result) {
    __shared__ int local_sum;

    if (threadIdx.x == 0) local_sum = 0;
    __syncthreads();
    int idx = threadIdx.x;
    if (idx < NUM_SUBQUEUES) {
        atomicAdd(&local_sum, subqueues[idx]->enq_count - subqueues[idx]->deq_count);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *result = local_sum;
    }
}
__global__ void reset_enq_counts_kernel(int* enq_counts) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < NUM_SUBQUEUES) {
        enq_counts[idx] = 0;
    }
}
void dcbq_enqueue_lcrq(DCBO_LCRQ* dcbq, int* batch, int N) {
    unsigned long seed = (unsigned long)time(NULL);
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    reset_enq_counts_kernel<<<blocks, BLOCK_SIZE>>>(dcbq->enq_counts);
    cudaDeviceSynchronize();
    dCBO_enqueue_phase1_lcrq<<<blocks, BLOCK_SIZE>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    cudaDeviceSynchronize();

    thrust::exclusive_scan(thrust::device,
                          dcbq->enq_counts, dcbq->enq_counts + NUM_SUBQUEUES,
                          dcbq->prefix_sum);
    cudaDeviceSynchronize();
    int block_size = 32;
    int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
    dCBO_enqueue_phase2_lcrq<<<num_blocks, block_size>>>(
        dcbq->subqueues, batch, dcbq->prefix_sum, N, dcbq->crq_pool, dcbq->crq_alloc_idx);
    cudaDeviceSynchronize();

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));  // Optional but safe
    
    sum_enq_counts_kernel<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_result);
    cudaDeviceSynchronize();
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Total  count here: %d\n", h_result);
    int num_prev = h_result;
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

__global__ void dCBO_dequeue_phase2_lcrq(
    lcrq_queue_t** subqueues, int* prefix_sum, int N, int* result) {
    int subq_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (subq_id >= NUM_SUBQUEUES) return;

    int start = prefix_sum[subq_id];
    int end = (subq_id != NUM_SUBQUEUES - 1) ? prefix_sum[subq_id + 1] : N;
    int n = end - start;
    if (n <= 0) return;
    int block_size = 128;
    int num_blocks = (n + block_size - 1) / block_size;
    lcrq_dequeue_kernel<<<num_blocks, block_size>>>(subqueues, subqueues[subq_id], &result[start] ,n);


}

int dcbq_dequeue_lcrq(DCBO_LCRQ* dcbq, int N) {
    unsigned long seed = (unsigned long)time(NULL);
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    reset_enq_counts_kernel<<<blocks, BLOCK_SIZE>>>(dcbq->enq_counts);
cudaDeviceSynchronize();
    dCBO_dequeue_phase1_lcrq<<<blocks, BLOCK_SIZE>>>(dcbq->subqueues, N, dcbq->enq_counts, seed);
    cudaDeviceSynchronize();

    thrust::exclusive_scan(thrust::device,
                          dcbq->enq_counts, dcbq->enq_counts + NUM_SUBQUEUES,
                          dcbq->prefix_sum);
    cudaDeviceSynchronize();

    int block_size = 32;
    int num_blocks = (NUM_SUBQUEUES + block_size - 1) / block_size;
    int* result;
    cudaMalloc((void**)&result, N * sizeof(int));

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));  // Optional but safe
    
    sum_enq_counts_kernel<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_result);
    cudaDeviceSynchronize();
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("Total  count: %d\n", h_result);
    int num_prev = h_result;
    

    dCBO_dequeue_phase2_lcrq<<<num_blocks, block_size>>>(
        dcbq->subqueues, dcbq->prefix_sum, N, result);
    
    cudaDeviceSynchronize();
    
        int* d_result1;
        cudaMalloc(&d_result1, sizeof(int));
        cudaMemset(d_result1, 0, sizeof(int));  // Optional but safe
        
        sum_enq_counts_kernel<<<1, NUM_SUBQUEUES>>>(dcbq->subqueues, d_result1);
        cudaDeviceSynchronize();
        int h_result1;
        cudaMemcpy(&h_result1, d_result1, sizeof(int), cudaMemcpyDeviceToHost);
        
        printf("Total  count new: %d\n", h_result1);
        int num_after = h_result1;
    int res=0;
    if(num_prev - num_after < N){res = N - num_prev + num_after;}
    return res;


}

void dcbq_dequeue_lcrq_iter(DCBO_LCRQ* dcbq, int N){

    int x=N,y;
    while(true){
    y=dcbq_dequeue_lcrq( dcbq, x);
    if(x==y || y==0)break;
    x=y;

    }

} 

int main() {
    DCBO_LCRQ dcbq_lcrq;
    dcbo_lcrq_init(&dcbq_lcrq);
    int N1=10000;
    int h_batch[N1];
    for(int i = 0; i < N1; i++) h_batch[i] = i + 1;
    int* d_batch;
    cudaMalloc(&d_batch, N1 * sizeof(int));
    cudaMemcpy(d_batch, h_batch, N1 * sizeof(int), cudaMemcpyHostToDevice);


     auto start = high_resolution_clock::now();
    dcbq_enqueue_lcrq(&dcbq_lcrq, d_batch, N1);
    auto end = high_resolution_clock::now();
    auto duration=duration_cast<microseconds>(end-start);
    printf("Time enq: %lld\n",duration.count());
    printf("After enqueues:\n");

    // debug_all_lcrqs<<<1,1>>>(dcbq_lcrq.subqueues, dcbq_lcrq.crq_pool);
    // cudaDeviceSynchronize();

    auto start2 = high_resolution_clock::now();
    dcbq_dequeue_lcrq_iter(&dcbq_lcrq, N1);
    auto end2 = high_resolution_clock::now();
    auto duration2=duration_cast<microseconds>(end2-start2);
    printf("Time deq: %lld\n",duration2.count());
    // debug_all_lcrqs<<<1,1>>>(dcbq_lcrq.subqueues, dcbq_lcrq.crq_pool);
    // cudaDeviceSynchronize();
    cudaFree(d_batch);
    
    // debug_all_lcrqs<<<1,1>>>(dcbq_lcrq.subqueues, dcbq_lcrq.crq_pool);
    // cudaDeviceSynchronize();
    cudaFree(d_batch);

    // Free other allocations as needed
    return 0;
}