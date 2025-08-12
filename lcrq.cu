#include <cuda.h>
#include <stdio.h>
#include <stdint.h>
#include <assert.h>
#include <chrono>

#define NUM_CRQS 64
#define R 50000
#define EMPTY 0xFFFFFFFF
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
               cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

using namespace std::chrono;
struct alignas(8) lcrq_cell_t {
    uint64_t data; // High 32: epoch, Low 32: value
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
    if (i < NUM_CRQS) {
        lcrq_crq_init(&crq_pool[i]);
    }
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
            //lcrq_crq_init(new_crq);
            //lcrq_crq_enqueue(new_crq, value);
            if (atomicCAS((unsigned long long*)&tail->next, (unsigned long long)nullptr, (unsigned long long)new_crq) == (unsigned long long)nullptr) {
                atomicCAS((unsigned long long*)&queue->tail, (unsigned long long)tail, (unsigned long long)new_crq);
                atomicAdd(crq_alloc_idx, 1);
               // return true;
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

__global__ void lcrq_dequeue_kernel(lcrq_queue_t* queue, int* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int val;
        if (lcrq_dequeue(queue, &val)) out[tid] = val;
        else out[tid] = -1;
    }
}

// Print the queue in FIFO order (device-side)
__device__ void device_print_lcrq_fifo(lcrq_queue_t* queue, lcrq_crq_t* crq_pool) {
    //printf("[Device LCRQ FIFO Print]\n");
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
                //printf("%d ", value);
                total++;
            }
        }
        crq = crq->next;
    }
    //printf("\n");
    printf("Total elements: %d\n", total);
}
__global__ void kernel_print_lcrq_fifo(lcrq_queue_t* queue, lcrq_crq_t* crq_pool) {
    if (threadIdx.x == 0 && blockIdx.x == 0) device_print_lcrq_fifo(queue, crq_pool);
}
__global__ void print_crq_alloc_idx(const int* d_crq_alloc_idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        printf(" d_crq_alloc_idx = %d\n",  *d_crq_alloc_idx);
}
__global__ void print_queue_counts(lcrq_queue_t* queue) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        printf("Enqueue count: %u, Dequeue count: %u\n", queue->enq_count, queue->deq_count);
}

int main() {
    
   int h_crq_alloc_idx = 1;
    int N=60000;
    lcrq_queue_t* d_queue;
    lcrq_crq_t* d_crq_pool;
    int* d_crq_alloc_idx;
    int* d_values;
    cudaMalloc(&d_values, N * sizeof(int));
    cudaMalloc(&d_crq_alloc_idx, sizeof(int));
    cudaMalloc(&d_queue, sizeof(lcrq_queue_t));
    cudaMalloc(&d_crq_pool, NUM_CRQS * sizeof(lcrq_crq_t));
    

    // Initialize all CRQs on device
    int block_size1 = 128;
    int num_blocks1 = (NUM_CRQS + block_size1 - 1) / block_size1;
    lcrq_crq_pool_init_kernel<<<num_blocks1, block_size1>>>(d_crq_pool);
    cudaDeviceSynchronize();

    // Initialize queue struct on host, then copy to device
    lcrq_queue_t h_queue_device;
    h_queue_device.head = d_crq_pool;
    h_queue_device.tail = d_crq_pool;
    cudaMemcpy(d_queue, &h_queue_device, sizeof(lcrq_queue_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_crq_alloc_idx, &h_crq_alloc_idx, sizeof(int), cudaMemcpyHostToDevice);

    int h_values[N];
    for (int i = 0; i < N; i++) h_values[i] = i;
    cudaMemcpy(d_values, h_values, N * sizeof(int), cudaMemcpyHostToDevice);

    int block_size = 128;
    int num_blocks = (N + block_size - 1) / block_size;
    int r = 5;


    auto start = high_resolution_clock::now();
    
lcrq_enqueue_kernel<<<num_blocks, block_size>>>(d_queue, d_values, N, d_crq_pool, d_crq_alloc_idx, r);
CUDA_CHECK(cudaGetLastError());
CUDA_CHECK(cudaDeviceSynchronize());
    auto end = high_resolution_clock::now();
    auto duration=duration_cast<microseconds>(end-start);
    printf("Time enq: %ld\n", duration.count());

    printf("After enqueues (device print):\n");
    kernel_print_lcrq_fifo<<<1, 1>>>(d_queue, d_crq_pool);
    // print_queue_counts<<<1,1>>>(d_queue);
    cudaDeviceSynchronize();
    
    int* d_out;
    cudaMalloc(&d_out, N * sizeof(int));
    auto start2 = high_resolution_clock::now();
    
    lcrq_dequeue_kernel<<<num_blocks, block_size>>>(d_queue, d_out, N);
    cudaDeviceSynchronize();

    printf("After dequeues (device print):\n");
    kernel_print_lcrq_fifo<<<1, 1>>>(d_queue, d_crq_pool);
    cudaDeviceSynchronize();
    auto end2 = high_resolution_clock::now();
    auto duration2=duration_cast<microseconds>(end2-start2);
    printf("Time deq: %ld\n", duration2.count());

    // print_queue_counts<<<1,1>>>(d_queue);
     //lcrq_enqueue_kernel<<<3, block_size>>>(d_queue, d_values, N, d_crq_pool, d_crq_alloc_idx);
    //  kernel_print_lcrq_fifo<<<1, 1>>>(d_queue, d_crq_pool);
    cudaDeviceSynchronize();

    cudaFree(d_queue);
    cudaFree(d_crq_pool);
    cudaFree(d_crq_alloc_idx);
    cudaFree(d_values);
    cudaFree(d_out);
    
    return 0;
}